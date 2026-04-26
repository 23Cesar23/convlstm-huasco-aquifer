"""
evaluate.py
Evaluation script for the ConvLSTM Seq2Seq model on the test set.
Computes global and per-timestep metrics (RMSE, NSE, KGE, R²) over DWT predictions,
reconstructs absolute water table (WT) for spatial maps and scatter plots,
and saves all figures and arrays to the run directory.

Author: César Gómez Montecino
Year: 2026
"""

import os

# Threading must be configured before importing TensorFlow
N_THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "44"))
os.environ["OMP_NUM_THREADS"]        = str(N_THREADS)
os.environ["MKL_NUM_THREADS"]        = str(N_THREADS)
os.environ["OPENBLAS_NUM_THREADS"]   = str(N_THREADS)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(N_THREADS)
os.environ["NUMEXPR_NUM_THREADS"]    = str(N_THREADS)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(N_THREADS)
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import numpy as np
from pathlib import Path
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_utils import (
    load_data, build_dataset,
    normalize_enc, normalize_dec, normalize_Y, denormalize_Y
)
from src.model_builder import build_convlstm_seq2seq


# --- Hydrological metrics ---
def nse(obs, sim):
    """Nash-Sutcliffe Efficiency."""
    num = np.sum((obs - sim) ** 2)
    den = np.sum((obs - np.mean(obs)) ** 2)
    return 1.0 - num / den if den > 1e-12 else np.nan


def kge_components(obs, sim):
    """Kling-Gupta Efficiency and its components (r, alpha, beta)."""
    r     = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim)  / np.std(obs)  if np.std(obs)  > 1e-12 else np.nan
    beta  = np.mean(sim) / np.mean(obs) if np.mean(obs) > 1e-12 else np.nan
    kge_val = 1.0 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return kge_val, r, alpha, beta


def kge(obs, sim):
    """Kling-Gupta Efficiency (scalar)."""
    return kge_components(obs, sim)[0]


# --- Paths ---
BASE_DIR   = Path(__file__).resolve().parents[1]
RUN_DIR    = BASE_DIR / "runs" / "seq2seq_delta_v2"
MODEL_PATH = RUN_DIR / "best_model.h5"
STATS_PATH = RUN_DIR / "stats.npy"
FIG_DIR    = RUN_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ACTIVE_MASK_PATH = BASE_DIR / "data" / "processed" / "metadata" / "active_mask.npy"

print("[INFO] RUN_DIR:    ", RUN_DIR.resolve())
print("[INFO] MODEL_PATH: ", MODEL_PATH.resolve())

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not STATS_PATH.exists():
    raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")

# --- Load data ---
WT, PP, EVT, Z = load_data(BASE_DIR)
active_mask = np.load(ACTIVE_MASK_PATH).astype(np.float32)
am     = active_mask.astype(bool)
inv_am = ~am

print("[INFO] Building dataset...")
(X_enc_train, X_dec_train, Y_train), \
(X_enc_val,   X_dec_val,   Y_val), \
(X_enc_test,  X_dec_test,  Y_test) = build_dataset(
    WT, PP, EVT, Z,
    active_mask=active_mask,
    horizon=30
)

print("[INFO] X_enc_test:", X_enc_test.shape)
print("[INFO] X_dec_test:", X_dec_test.shape)
print("[INFO] Y_test:    ", Y_test.shape)

stats = np.load(STATS_PATH, allow_pickle=True).item()
print("[INFO] Normalization stats:")
for k, v in stats.items():
    print(f"  {k}: {float(v):.6f}")

# --- Fix NaN values ---
# DWT: neutral fill = 0.0 (no change); WT encoder: fill with active mean
Y_test[:, :, inv_am, 0] = 0.0
Y_test[:, :, am, 0] = np.where(np.isfinite(Y_test[:, :, am, 0]), Y_test[:, :, am, 0], 0.0)
vals_active = X_enc_test[:, :, am, 0]
vals_active = vals_active[np.isfinite(vals_active)]
fill_wt = float(vals_active.mean()) if vals_active.size > 0 else 0.0
X_enc_test[:, :, inv_am, 0] = 0.0
X_enc_test[:, :, am, 0] = np.where(np.isfinite(X_enc_test[:, :, am, 0]), X_enc_test[:, :, am, 0], fill_wt)

# Save initial WT for absolute WT reconstruction
wt0_test = X_enc_test[:, 0, :, :, 0].copy()  # (N, H, W)

# --- Normalize test set ---
X_enc_test_n = normalize_enc(X_enc_test, stats)
X_dec_test_n = normalize_dec(X_dec_test, stats)
Y_test_n     = normalize_Y(Y_test, stats)

X_enc_test_n = np.nan_to_num(X_enc_test_n, nan=0.0, posinf=0.0, neginf=0.0)
X_dec_test_n = np.nan_to_num(X_dec_test_n, nan=0.0, posinf=0.0, neginf=0.0)
Y_test_n     = np.nan_to_num(Y_test_n,     nan=0.0, posinf=0.0, neginf=0.0)

# --- Load model and predict ---
print("[INFO] Rebuilding model architecture...")
model = build_convlstm_seq2seq(
    height=270, width=253,
    active_mask=active_mask,
    horizon=30, enc_channels=3, dec_channels=4
)
model.load_weights(MODEL_PATH)
print("[OK] Weights loaded")

print("[INFO] Running predictions on test set...")
y_pred_n = model.predict([X_enc_test_n, X_dec_test_n], batch_size=4, verbose=1)
print("y_pred_n finite?", np.isfinite(y_pred_n).all(), "| NaNs:", np.isnan(y_pred_n).sum())

# --- Mask predictions ---
mask_4d  = active_mask[np.newaxis, np.newaxis, :, :, np.newaxis]
obs      = np.where(mask_4d, Y_test_n, np.nan)
sim      = np.where(mask_4d, y_pred_n, np.nan)
obs_flat = obs[..., 0]  # (N, 30, H, W)
sim_flat = sim[..., 0]  # (N, 30, H, W)

valid   = (~np.isnan(obs_flat)) & np.isfinite(sim_flat)
obs_all = obs_flat[valid]
sim_all = sim_flat[valid]
print(f"[INFO] Evaluated points: {obs_all.size:,}")

obs_real_delta = obs_all * stats["sdDWT"] + stats["muDWT"]
sim_real_delta = sim_all * stats["sdDWT"] + stats["muDWT"]

# --- Global metrics ---
rmse_m = np.sqrt(np.mean((sim_real_delta - obs_real_delta)**2))
bias_m = np.mean(sim_real_delta - obs_real_delta)

if obs_all.size > 10 and np.std(obs_all) > 1e-12 and np.std(sim_all) > 1e-12:
    r2 = np.corrcoef(obs_all, sim_all)[0, 1]**2
else:
    r2 = np.nan

nse_val              = nse(obs_real_delta, sim_real_delta)
kge_val, r_k, alpha, beta = kge_components(obs_real_delta, sim_real_delta)

print("=" * 50)
print("[METRICS] Global results on test set (DWT)")
print("=" * 50)
print(f"  RMSE  = {rmse_m:.4f} m")
print(f"  Bias  = {bias_m:.4f} m")
print(f"  R²    = {r2:.6f}")
print(f"  NSE   = {nse_val:.6f}")
print(f"  KGE   = {kge_val:.6f}")
print(f"    r (correlation) = {r_k:.4f}")
print(f"    α (variability) = {alpha:.4f}  (ideal=1)")
print(f"    β (bias ratio)  = {beta:.4f}  (ideal=1)")
print("=" * 50)

metrics_path = RUN_DIR / "metrics.txt"
with open(metrics_path, "w") as f:
    f.write("Global metrics — ConvLSTM Seq2Seq DWT — Test Set\n")
    f.write("=" * 50 + "\n")
    f.write(f"RMSE  = {rmse_m:.4f} m\n")
    f.write(f"Bias  = {bias_m:.4f} m\n")
    f.write(f"R²    = {r2:.6f}\n")
    f.write(f"NSE   = {nse_val:.6f}\n")
    f.write(f"KGE   = {kge_val:.6f}\n")
    f.write(f"  r (correlation) = {r_k:.4f}\n")
    f.write(f"  α (variability) = {alpha:.4f}\n")
    f.write(f"  β (bias ratio)  = {beta:.4f}\n")
print(f"[OK] Metrics saved to: {metrics_path}")

# --- Reconstruct absolute WT: WT_pred = WT0 + DWT_pred ---
delta_obs  = obs_flat * stats["sdDWT"] + stats["muDWT"]  # (N, 30, H, W)
delta_pred = sim_flat * stats["sdDWT"] + stats["muDWT"]  # (N, 30, H, W)

wt0_bc      = wt0_test[:, np.newaxis, :, :]  # (N, 1, H, W)
wt_obs_abs  = wt0_bc + delta_obs             # (N, 30, H, W)
wt_pred_abs = wt0_bc + delta_pred            # (N, 30, H, W)

wt_obs_abs[:, :, ~am]  = np.nan
wt_pred_abs[:, :, ~am] = np.nan

# --- Per-timestep metrics ---
rmse_per_step = []
nse_per_step  = []
kge_per_step  = []

for step in range(obs_flat.shape[1]):
    o = obs_flat[:, step, :, :]
    s = sim_flat[:, step, :, :]
    v = (~np.isnan(o)) & np.isfinite(s)
    if v.sum() > 0:
        o_r = o[v] * stats["sdDWT"] + stats["muDWT"]
        s_r = s[v] * stats["sdDWT"] + stats["muDWT"]
        rmse_per_step.append(np.sqrt(np.mean((s_r - o_r)**2)))
        nse_per_step.append(nse(o_r, s_r))
        kge_per_step.append(kge(o_r, s_r))
    else:
        rmse_per_step.append(np.nan)
        nse_per_step.append(np.nan)
        kge_per_step.append(np.nan)

days = range(1, 31)

plt.figure(figsize=(8, 4))
plt.plot(days, rmse_per_step, marker="o", ms=4)
plt.xlabel("Forecast Day")
plt.ylabel("RMSE DWT (m)")
plt.title("RMSE — Day 1 to Day 30")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "rmse_per_step.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(days, nse_per_step, marker="o", ms=4, color="green")
plt.axhline(y=1.0,  color="r",      linestyle="--", alpha=0.5, label="Perfect (1.0)")
plt.axhline(y=0.65, color="orange", linestyle="--", alpha=0.5, label="Acceptable threshold (0.65)")
plt.xlabel("Forecast Day")
plt.ylabel("NSE")
plt.title("NSE — Day 1 to Day 30")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "nse_per_step.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(days, kge_per_step, marker="o", ms=4, color="purple")
plt.axhline(y=1.0,  color="r",      linestyle="--", alpha=0.5, label="Perfect (1.0)")
plt.axhline(y=0.75, color="orange", linestyle="--", alpha=0.5, label="Acceptable threshold (0.75)")
plt.xlabel("Forecast Day")
plt.ylabel("KGE")
plt.title("KGE — Day 1 to Day 30")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "kge_per_step.png", dpi=300)
plt.close()

print("[OK] Per-timestep metrics saved")

# --- Scatter plot (reconstructed absolute WT) ---
wt_obs_flat  = wt_obs_abs.reshape(-1)
wt_pred_flat = wt_pred_abs.reshape(-1)
valid_abs    = np.isfinite(wt_obs_flat) & np.isfinite(wt_pred_flat)
wt_obs_flat  = wt_obs_flat[valid_abs]
wt_pred_flat = wt_pred_flat[valid_abs]

max_pts = 200_000
if wt_obs_flat.size > max_pts:
    rng      = np.random.default_rng(42)
    idxs     = rng.choice(wt_obs_flat.size, size=max_pts, replace=False)
    obs_plot = wt_obs_flat[idxs]
    sim_plot = wt_pred_flat[idxs]
else:
    obs_plot = wt_obs_flat
    sim_plot = wt_pred_flat

plt.figure(figsize=(6, 6))
plt.scatter(obs_plot, sim_plot, s=10, alpha=0.3, edgecolors="k", linewidths=0.2)
lims = [min(obs_plot.min(), sim_plot.min()), max(obs_plot.max(), sim_plot.max())]
plt.plot(lims, lims, "r", label="1:1")
plt.xlabel("Physical Model WT (m)")
plt.ylabel("AI Model WT (m)")
plt.title(f"Reconstructed Absolute WT | RMSE DWT={rmse_m:.3f} m | R²={r2:.4f}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "scatter_obs_vs_pred.png", dpi=300)
plt.close()
print("[OK] Scatter plot saved")

# --- Training loss curves ---
history_path = RUN_DIR / "history.npy"
if history_path.exists():
    history = np.load(history_path, allow_pickle=True).item()
    plt.figure(figsize=(6, 4))
    plt.plot(history.get("loss", []),     label="Train loss")
    plt.plot(history.get("val_loss", []), label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training curves — DWT")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "loss_curves.png", dpi=300)
    plt.close()
    print("[OK] Loss curves saved")
else:
    print("[WARN] history.npy not found, skipping loss curves")

# --- Spatial maps (best and worst samples by RMSE) ---
rmse_per_sample = np.sqrt(
    np.nanmean((wt_obs_abs - wt_pred_abs)**2, axis=(1, 2, 3))
)
idx_best  = int(np.nanargmin(rmse_per_sample))
idx_worst = int(np.nanargmax(rmse_per_sample))

# --- Save arrays for figure regeneration ---
print("[INFO] Saving arrays for figure regeneration...")
np.save(FIG_DIR / "wt_obs_abs.npy",      wt_obs_abs.astype(np.float32))
np.save(FIG_DIR / "wt_pred_abs.npy",     wt_pred_abs.astype(np.float32))
np.save(FIG_DIR / "wt0_test.npy",        wt0_test.astype(np.float32))
np.save(FIG_DIR / "rmse_per_step.npy",   np.array(rmse_per_step,  dtype=np.float32))
np.save(FIG_DIR / "nse_per_step.npy",    np.array(nse_per_step,   dtype=np.float32))
np.save(FIG_DIR / "kge_per_step.npy",    np.array(kge_per_step,   dtype=np.float32))
np.save(FIG_DIR / "rmse_per_sample.npy", rmse_per_sample.astype(np.float32))
print("[OK] Arrays saved to:", FIG_DIR)


def plot_obs_pred_map(idx_sample, step=0, tag=""):
    """Plot side-by-side observed vs predicted WT maps with residual."""
    obs_map_m  = np.where(am, wt_obs_abs[idx_sample,  step], np.nan)
    pred_map_m = np.where(am, wt_pred_abs[idx_sample, step], np.nan)
    resid      = obs_map_m - pred_map_m

    vmin = np.nanmin([np.nanmin(obs_map_m), np.nanmin(pred_map_m)])
    vmax = np.nanmax([np.nanmax(obs_map_m), np.nanmax(pred_map_m)])

    cmap_abs = plt.cm.turbo.copy();  cmap_abs.set_bad(color="white")
    cmap_div = plt.cm.RdBu_r.copy(); cmap_div.set_bad(color="white")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].imshow(obs_map_m,  vmin=vmin, vmax=vmax, cmap=cmap_abs)
    axes[0].set_title("Physical Model WT (m)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(pred_map_m, vmin=vmin, vmax=vmax, cmap=cmap_abs)
    axes[1].set_title("AI Model WT (m)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    abs_max = np.nanpercentile(np.abs(resid), 98)
    im2 = axes[2].imshow(resid, cmap=cmap_div, vmin=-abs_max, vmax=abs_max)
    axes[2].set_title("Residual: Physical - AI (m)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    rmse_map = np.sqrt(np.nanmean(resid**2))
    fig.suptitle(f"{tag} | sample={idx_sample} step={step+1} | RMSE={rmse_map:.2f} m")
    plt.tight_layout()

    fname = FIG_DIR / f"map_{tag}_sample{idx_sample:04d}_step{step+1:02d}.png"
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"[OK] Map saved: {fname.name}")


for idx, tag in [(idx_best, "best"), (idx_worst, "worst")]:
    plot_obs_pred_map(idx, step=0,  tag=tag)
    plot_obs_pred_map(idx, step=14, tag=tag)

print("\n[OK] Evaluation complete. Figures saved to:", FIG_DIR)