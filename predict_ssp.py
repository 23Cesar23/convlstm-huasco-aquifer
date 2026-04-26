"""
predict_ssp.py
Autoregressive ConvLSTM rollout for climate projections 2008-2100.
Scenarios: SSP2-4.5 and SSP5-8.5.

Flow:
  - Loads distributed PP and EVT for each SSP scenario (nt_ssp, H, W)
  - Initial state: last day of WT_1999_2008.npy
  - Autoregressive rollout over chained 30-day windows:
      WT[t+30] = WT[t] + DWT_predicted[-1]
  - Saves full spatial maps every SAVE_EVERY windows (~1 year)
  - Saves mean spatial WT time series per window
  - Computes and saves SSP585 - SSP245 spatial difference
  - Generates figures: time series, maps at 2100, snapshots at 2030/2060/2100

Outputs (in runs/seq2seq_delta_v2/ssp_projections/):
  wt_mean_SSP245.npy / wt_mean_SSP585.npy    -> mean WT series (n_windows,)
  wt_maps_SSP245.npy / wt_maps_SSP585.npy    -> saved maps (n_saved, H, W)
  wt_maps_diff_585_245.npy                   -> spatial difference SSP585 - SSP245
  figures/wt_mean_series.png                 -> time series 2008-2100
  figures/wt_diff_series.png                 -> scenario difference
  figures/wt_maps_2100.png                   -> maps at end of period
  figures/wt_maps_evolution.png              -> snapshots at 2030, 2060, 2100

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gc

import tensorflow as tf
from src.model_builder import build_convlstm_seq2seq
from src.data_utils import normalize_enc, normalize_dec, denormalize_Y


# --- Paths ---
PROJ_DATA = Path("/home/cgomezm/CONVLSTM_MODIFICADA/data_proyecciones/data")
RUN_DIR   = Path("/home/cgomezm/CONVLSTM_MODIFICADA/runs/seq2seq_delta_v2")
SSP_DIR   = PROJ_DATA / "maps_npy"
OUT_DIR   = RUN_DIR / "ssp_projections"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = RUN_DIR / "best_model.h5"
STATS_PATH = RUN_DIR / "stats.npy"
MASK_PATH  = PROJ_DATA / "active_mask.npy"
Z_PATH     = PROJ_DATA / "Z.npy"
WT_PATH    = PROJ_DATA / "WT_1999_2008.npy"

# --- Parameters ---

HORIZON    = 30   # window length in days
SAVE_EVERY = 12   # save a full spatial map every N windows (~1 year)

SCENARIOS = {
    "SSP245": {"pp": SSP_DIR / "PP_map_SSP245.npy",  "evt": SSP_DIR / "EVT_map_SSP245.npy"},
    "SSP585": {"pp": SSP_DIR / "PP_map_SSP585.npy",  "evt": SSP_DIR / "EVT_map_SSP585.npy"},
}

# --- Load infrastructure ---
print("[INFO] Loading model, stats and masks...")
stats       = np.load(STATS_PATH, allow_pickle=True).item()
active_mask = np.load(MASK_PATH).astype(np.float32)
am          = active_mask.astype(bool)
Z           = np.load(Z_PATH).astype(np.float32)    # (H, W)
WT_hist     = np.load(WT_PATH).astype(np.float32)   # (nt, H, W)
H, W        = active_mask.shape

wt_init = WT_hist[-1].copy()  # initial state: last day of historical period
print(f"[INFO] Initial WT: mean={np.nanmean(wt_init[am]):.2f} m (last day of WT_1999_2008)")
del WT_hist; gc.collect()

model = build_convlstm_seq2seq(
    height=H, width=W,
    active_mask=active_mask,
    horizon=HORIZON,
    enc_channels=3,
    dec_channels=4
)
model.load_weights(str(MODEL_PATH))
print("[OK] Model loaded")

# Static tensors reused across windows
Z_enc = Z[np.newaxis, :, :, np.newaxis].astype(np.float32)               # (1, H, W, 1)
M_enc = active_mask[np.newaxis, :, :, np.newaxis]                         # (1, H, W, 1)
Z_seq = np.tile(Z[np.newaxis, :, :, np.newaxis], (HORIZON, 1, 1, 1)).astype(np.float32)  # (30, H, W, 1)
M_seq = np.tile(active_mask[np.newaxis, :, :, np.newaxis], (HORIZON, 1, 1, 1))           # (30, H, W, 1)


# --- Rollout ---
def run_rollout(pp_ssp, evt_ssp, scenario_name):
    """
    Run autoregressive rollout for one SSP scenario.

    Parameters
    ----------
    pp_ssp, evt_ssp : np.ndarray of shape (nt_ssp, H, W)
        Daily precipitation and evapotranspiration forcing.
    scenario_name : str
        Scenario label, e.g. "SSP245" or "SSP585".

    Returns
    -------
    wt_mean_series : np.ndarray of shape (n_windows,)
        Spatially averaged WT per window.
    wt_maps_saved : np.ndarray of shape (n_saved, H, W)
        Full spatial maps saved every SAVE_EVERY windows.
    map_window_idx : list of int
        Window indices of saved maps.
    """
    nt_ssp    = pp_ssp.shape[0]
    n_windows = (nt_ssp - HORIZON) // HORIZON
    print(f"\n[{scenario_name}] nt_ssp={nt_ssp} days -> {n_windows} windows of {HORIZON} days")

    current_wt   = wt_init.copy()
    wt_mean_list = []
    wt_maps_list = []
    map_idx_list = []

    for w in range(n_windows):
        t_start = w * HORIZON

        wt0   = current_wt[:, :, np.newaxis]
        wt0   = np.where(am[:, :, np.newaxis], wt0, 0.0).astype(np.float32)
        x_enc = np.concatenate([wt0[np.newaxis], Z_enc, M_enc], axis=-1)[np.newaxis]  # (1, 1, H, W, 3)

        pp_w  = pp_ssp[t_start:t_start + HORIZON,  :, :, np.newaxis]  # (30, H, W, 1)
        evt_w = evt_ssp[t_start:t_start + HORIZON, :, :, np.newaxis]  # (30, H, W, 1)
        x_dec = np.concatenate([pp_w, evt_w, Z_seq, M_seq], axis=-1)[np.newaxis]  # (1, 30, H, W, 4)

        x_enc_n = np.nan_to_num(normalize_enc(x_enc, stats), nan=0.0, posinf=0.0, neginf=0.0)
        x_dec_n = np.nan_to_num(normalize_dec(x_dec, stats), nan=0.0, posinf=0.0, neginf=0.0)

        delta_n    = model.predict([x_enc_n, x_dec_n], verbose=0)  # (1, 30, H, W, 1)
        delta_last = denormalize_Y(delta_n, stats)[0, -1, :, :, 0] # (H, W)
        current_wt = np.where(am, current_wt + delta_last, np.nan)

        wt_mean_list.append(float(np.nanmean(current_wt[am])))

        if w % SAVE_EVERY == 0 or w == n_windows - 1:
            wt_maps_list.append(current_wt.copy())
            map_idx_list.append(w)

        if w % 50 == 0:
            print(f"  [{scenario_name}] window {w}/{n_windows} | mean WT={wt_mean_list[-1]:.2f} m")

    wt_mean_series = np.array(wt_mean_list, dtype=np.float32)
    wt_maps_saved  = np.stack(wt_maps_list, axis=0)
    print(f"[{scenario_name}] Rollout complete. Final mean WT={wt_mean_series[-1]:.2f} m")
    return wt_mean_series, wt_maps_saved, map_idx_list


# --- Run scenarios ---
results = {}

for scen, paths in SCENARIOS.items():
    print(f"\n[INFO] Loading {scen} forcing data...")
    pp_ssp  = np.load(paths["pp"]).astype(np.float32)
    evt_ssp = np.load(paths["evt"]).astype(np.float32)
    print(f"  PP: {pp_ssp.shape} | EVT: {evt_ssp.shape}")

    wt_mean, wt_maps, map_idx = run_rollout(pp_ssp, evt_ssp, scen)

    np.save(OUT_DIR / f"wt_mean_{scen}.npy",        wt_mean)
    np.save(OUT_DIR / f"wt_maps_{scen}.npy",        wt_maps)
    np.save(OUT_DIR / f"map_window_idx_{scen}.npy", np.array(map_idx))

    results[scen] = {"wt_mean": wt_mean, "wt_maps": wt_maps, "map_idx": map_idx}
    print(f"[OK] {scen} saved to {OUT_DIR}")
    del pp_ssp, evt_ssp; gc.collect()


# --- SSP585 - SSP245 difference ---
print("\n[INFO] Computing SSP585 - SSP245 difference...")
mean_245 = results["SSP245"]["wt_mean"]
mean_585 = results["SSP585"]["wt_mean"]
n_common  = min(len(mean_245), len(mean_585))
diff_mean = mean_585[:n_common] - mean_245[:n_common]
np.save(OUT_DIR / "wt_mean_diff_585_245.npy", diff_mean)

maps_245  = results["SSP245"]["wt_maps"]
maps_585  = results["SSP585"]["wt_maps"]
n_maps    = min(len(maps_245), len(maps_585))
diff_maps = maps_585[:n_maps] - maps_245[:n_maps]
np.save(OUT_DIR / "wt_maps_diff_585_245.npy", diff_maps)
print(f"[OK] Difference saved: mean shape={diff_mean.shape} | maps shape={diff_maps.shape}")


# --- Figures ---
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

def windows_to_years(n_windows, start_year=2008):
    """Convert window indices to approximate calendar years."""
    return np.array([start_year + (w * HORIZON) / 365.25 for w in range(n_windows)])

years_245  = windows_to_years(len(mean_245))
years_585  = windows_to_years(len(mean_585))
years_diff = windows_to_years(n_common)

cmap_wt  = plt.cm.turbo.copy();  cmap_wt.set_bad("white")
cmap_div = plt.cm.RdBu_r.copy(); cmap_div.set_bad("white")

# Fig 1: Mean WT time series
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(years_245, mean_245, color="#2196F3", lw=1.5, label="SSP2-4.5")
ax.plot(years_585, mean_585, color="#F44336", lw=1.5, label="SSP5-8.5")
ax.set_xlabel("Year")
ax.set_ylabel("Mean spatial WT (m a.s.l.)")
ax.set_title("Mean water table — Projection 2008–2100")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "wt_mean_series.png", dpi=300)
plt.close()
print("[OK] wt_mean_series.png")

# Fig 2: SSP585 - SSP245 difference time series
fig, ax = plt.subplots(figsize=(12, 4))
ax.axhline(0, color="k", lw=0.8, linestyle="--")
ax.fill_between(years_diff, diff_mean, 0, where=(diff_mean < 0),
                color="#F44336", alpha=0.3, label="SSP585 < SSP245")
ax.fill_between(years_diff, diff_mean, 0, where=(diff_mean >= 0),
                color="#4CAF50", alpha=0.3, label="SSP585 > SSP245")
ax.plot(years_diff, diff_mean, color="#333", lw=1)
ax.set_xlabel("Year")
ax.set_ylabel("DWT (m)  [SSP585 - SSP245]")
ax.set_title("Water table difference between scenarios")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "wt_diff_series.png", dpi=300)
plt.close()
print("[OK] wt_diff_series.png")

# Fig 3: Spatial maps at ~2100
map_245_end  = np.where(am, results["SSP245"]["wt_maps"][-1], np.nan)
map_585_end  = np.where(am, results["SSP585"]["wt_maps"][-1], np.nan)
map_diff_end = map_585_end - map_245_end
vmin    = np.nanmin([np.nanmin(map_245_end), np.nanmin(map_585_end)])
vmax    = np.nanmax([np.nanmax(map_245_end), np.nanmax(map_585_end)])
abs_max = np.nanpercentile(np.abs(map_diff_end), 98)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
im0 = axes[0].imshow(map_245_end,  cmap=cmap_wt,  vmin=vmin, vmax=vmax)
axes[0].set_title("WT SSP2-4.5 (~2100) (m)")
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
im1 = axes[1].imshow(map_585_end,  cmap=cmap_wt,  vmin=vmin, vmax=vmax)
axes[1].set_title("WT SSP5-8.5 (~2100) (m)")
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
im2 = axes[2].imshow(map_diff_end, cmap=cmap_div, vmin=-abs_max, vmax=abs_max)
axes[2].set_title("Difference SSP585 - SSP245 (m)")
plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
plt.suptitle("Projected water table at ~2100", y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "wt_maps_2100.png", dpi=300, bbox_inches="tight")
plt.close()
print("[OK] wt_maps_2100.png")

# Fig 4: Snapshots at 2030, 2060, 2100
def year_to_window(year, start_year=2008):
    return int((year - start_year) * 365.25 / HORIZON)

target_years = [2030, 2060, 2100]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for col, yr in enumerate(target_years):
    w_target = year_to_window(yr)
    idx_245  = min(range(len(results["SSP245"]["map_idx"])),
                   key=lambda i: abs(results["SSP245"]["map_idx"][i] - w_target))
    idx_585  = min(range(len(results["SSP585"]["map_idx"])),
                   key=lambda i: abs(results["SSP585"]["map_idx"][i] - w_target))
    m245  = np.where(am, results["SSP245"]["wt_maps"][idx_245], np.nan)
    m585  = np.where(am, results["SSP585"]["wt_maps"][idx_585], np.nan)
    vmin_ = np.nanmin([np.nanmin(m245), np.nanmin(m585)])
    vmax_ = np.nanmax([np.nanmax(m245), np.nanmax(m585)])
    im = axes[0, col].imshow(m245, cmap=cmap_wt, vmin=vmin_, vmax=vmax_)
    axes[0, col].set_title(f"SSP2-4.5 ~{yr}")
    plt.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.04)
    im = axes[1, col].imshow(m585, cmap=cmap_wt, vmin=vmin_, vmax=vmax_)
    axes[1, col].set_title(f"SSP5-8.5 ~{yr}")
    plt.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)

plt.suptitle("Water table evolution by scenario", y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "wt_maps_evolution.png", dpi=300, bbox_inches="tight")
plt.close()
print("[OK] wt_maps_evolution.png")

print(f"\n[OK] SSP projection complete. Outputs: {OUT_DIR}")
print(f"     Figures: {FIG_DIR}")