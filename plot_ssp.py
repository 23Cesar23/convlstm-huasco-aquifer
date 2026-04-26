"""
plot_ssp.py
Regenerates SSP projection figures from pre-saved .npy arrays.
Does not require running the rollout or loading the model.

Outputs (in ssp_projections/figures/):
  wt_mean_series.png     -> mean WT time series 2008-2100
  wt_diff_series.png     -> SSP585 - SSP245 difference
  wt_maps_2100.png       -> spatial maps at end of period
  wt_maps_evolution.png  -> snapshots at 2030, 2060, 2100

Author: César Gómez Montecino
Year: 2026
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


# --- Paths ---
MASK_PATH = Path("/home/cgomezm/CONVLSTM_MODIFICADA/data_proyecciones/data/active_mask.npy")
OUT_DIR   = Path("/home/cgomezm/CONVLSTM_MODIFICADA/runs/seq2seq_delta_v2/ssp_projections")
FIG_DIR   = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


# --- Parameters ---
WT_VMIN    = 3700
WT_VMAX    = 4100
HORIZON    = 30
START_YEAR = 2008


# --- Load data ---
print("[INFO] Loading saved arrays...")
am = np.load(MASK_PATH).astype(bool)

mean_245  = np.load(OUT_DIR / "wt_mean_SSP245.npy")
mean_585  = np.load(OUT_DIR / "wt_mean_SSP585.npy")
maps_245  = np.load(OUT_DIR / "wt_maps_SSP245.npy")   # (n_saved, H, W)
maps_585  = np.load(OUT_DIR / "wt_maps_SSP585.npy")
idx_245   = np.load(OUT_DIR / "map_window_idx_SSP245.npy").tolist()
idx_585   = np.load(OUT_DIR / "map_window_idx_SSP585.npy").tolist()
diff_mean = np.load(OUT_DIR / "wt_mean_diff_585_245.npy")

print(f"  SSP245: {len(mean_245)} windows | {maps_245.shape[0]} saved maps")
print(f"  SSP585: {len(mean_585)} windows | {maps_585.shape[0]} saved maps")


# --- Time axes ---
def windows_to_years(n, start=START_YEAR):
    """Convert window indices to approximate calendar years."""
    return np.array([start + (w * HORIZON) / 365.25 for w in range(n)])

years_245  = windows_to_years(len(mean_245))
years_585  = windows_to_years(len(mean_585))
years_diff = windows_to_years(len(diff_mean))


# --- Colormaps ---
cmap_wt  = plt.cm.turbo.copy();  cmap_wt.set_bad("white")
cmap_div = plt.cm.RdBu_r.copy(); cmap_div.set_bad("white")


# --- Fig 1: Mean WT time series ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(years_245, mean_245, color="#2196F3", lw=1.5, label="SSP2-4.5")
ax.plot(years_585, mean_585, color="#F44336", lw=1.5, label="SSP5-8.5")
ax.set_xlabel("Year")
ax.set_ylabel("Mean spatial WT (m a.s.l.)")
ax.set_title("Mean water table — Projection 2008–2100")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "wt_mean_series.png", dpi=300)
plt.close()
print("[OK] wt_mean_series.png")


# --- Fig 2: SSP585 - SSP245 difference ---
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
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "wt_diff_series.png", dpi=300)
plt.close()
print("[OK] wt_diff_series.png")


# --- Fig 3: Spatial maps at ~2100 ---
map_245_end  = np.where(am, maps_245[-1], np.nan)
map_585_end  = np.where(am, maps_585[-1], np.nan)
map_diff_end = map_585_end - map_245_end
abs_max      = np.nanpercentile(np.abs(map_diff_end), 98)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
im0 = axes[0].imshow(map_245_end,  cmap=cmap_wt,  vmin=WT_VMIN, vmax=WT_VMAX)
axes[0].set_title("WT SSP2-4.5 (~2100) (m)")
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
im1 = axes[1].imshow(map_585_end,  cmap=cmap_wt,  vmin=WT_VMIN, vmax=WT_VMAX)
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


# --- Fig 4: Evolution snapshots at 2030, 2060, 2100 ---
def year_to_window(year, start=START_YEAR):
    return int((year - start) * 365.25 / HORIZON)

target_years = [2030, 2060, 2100]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for col, yr in enumerate(target_years):
    w_target = year_to_window(yr)
    i245 = min(range(len(idx_245)), key=lambda i: abs(idx_245[i] - w_target))
    i585 = min(range(len(idx_585)), key=lambda i: abs(idx_585[i] - w_target))
    m245 = np.where(am, maps_245[i245], np.nan)
    m585 = np.where(am, maps_585[i585], np.nan)
    im = axes[0, col].imshow(m245, cmap=cmap_wt, vmin=WT_VMIN, vmax=WT_VMAX)
    axes[0, col].set_title(f"SSP2-4.5 ~{yr}")
    plt.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.04)
    im = axes[1, col].imshow(m585, cmap=cmap_wt, vmin=WT_VMIN, vmax=WT_VMAX)
    axes[1, col].set_title(f"SSP5-8.5 ~{yr}")
    plt.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)

plt.suptitle("Water table evolution by scenario", y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "wt_maps_evolution.png", dpi=300, bbox_inches="tight")
plt.close()
print("[OK] wt_maps_evolution.png")

print(f"\n[OK] Figures saved to: {FIG_DIR}")