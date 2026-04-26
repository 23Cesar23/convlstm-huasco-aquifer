
"""
data_utils.py
Data loading, window construction and normalization utilities
for the ConvLSTM Encoder-Decoder (Seq2Seq) model.

Window structure (for each day t):
    X_enc[t]: (1, H, W, 3) -> [Wt[t], Z, MASK]                              Initial State
    X_dec[t]: (30, H, W, 4) -> [PP[t+1:t+31], EVT[t+1:t+31], Z, MASK]       Future Forcing
    Y[t]: (30, H, W, 1) -> DWT[t+1:t+31] = WT[t+1:t+31] - WT[t]

Rollout update rule:
    WT[t+30] = WT[t] + Y_pred[t][-1]

Author: César Gómez Montecino
Year: 2026
"""

import numpy as np
from pathlib import Path
DTYPE = np.float32


def load_data(base_dir: Path):
    data_dir = base_dir / "data"
    wt_path   = data_dir / "processed" / "heads"    / "WT_1999_2008.npy"
    meta_path = data_dir / "processed" / "metadata"

    pp_path  = meta_path / "PP_1999_2008_distributed.npy"
    evt_path = meta_path / "EVT_1999_2008_distributed.npy"
    z_path   = meta_path / "Z.npy"

    WT  = np.load(wt_path).astype(DTYPE)   # (nt, H, W)
    PP  = np.load(pp_path).astype(DTYPE)   # (nt, H, W)
    EVT = np.load(evt_path).astype(DTYPE)  # (nt, H, W)
    Z   = np.load(z_path).astype(DTYPE)    # (H, W)

    return WT, PP, EVT, Z


def build_dataset(WT, PP, EVT, Z, active_mask, horizon=30, train_frac=0.70, val_frac=0.15):
    """
    Build train/val/test splits with Y=DWT (change relative to initial day t).

    Returns
    -------
    (X_enc_train, X_dec_train, Y_train),
    (X_enc_val,   X_dec_val,   Y_val),
    (X_enc_test,  X_dec_test,  Y_test)

    Shapes:
      X_enc_* : (n, 1,       H, W, 3)  [WT_0, Z, MASK]
      X_dec_* : (n, horizon, H, W, 4)  [PP, EVT, Z, MASK]
      Y_*     : (n, horizon, H, W, 1)  ΔWT = WT[t+1:t+31] - WT[t]
    """
    WT = np.asarray(WT, dtype=DTYPE)
    PP = np.asarray(PP, dtype=DTYPE)
    EVT = np.asarray(EVT, dtype=DTYPE)
    Z = np.asarray(Z, dtype=DTYPE)
    active_mask = np.asarray(active_mask).astype(bool)

    nt, H, W = WT.shape
    assert PP.shape  == (nt, H, W), f"PP shape mismatch: {PP.shape}"
    assert EVT.shape == (nt, H, W), f"EVT shape mismatch: {EVT.shape}"
    assert Z.shape   == (H, W),     f"Z shape mismatch: {Z.shape}"
    assert active_mask.shape == (H, W)

    n_samples = nt - horizon
    assert n_samples > 0, f"No samples available: nt={nt}, horizon={horizon}"

    n_train = int(n_samples * train_frac)
    n_val   = int(n_samples * val_frac)
    n_test  = n_samples - n_train - n_val

    print(f"[INFO] n_samples={n_samples} | train={n_train} val={n_val} test={n_test}")

    Z_enc = Z[None, :, :, None].astype(DTYPE)            # (1, H, W, 1)
    M_enc = active_mask[None, :, :, None].astype(DTYPE)  # (1, H, W, 1)
    Z_seq = np.tile(Z[None, :, :, None],           (horizon, 1, 1, 1)).astype(DTYPE)  # (horizon, H, W, 1)
    M_seq = np.tile(active_mask[None, :, :, None], (horizon, 1, 1, 1)).astype(DTYPE)  # (horizon, H, W, 1)

    def alloc(n):
        X_enc = np.empty((n, 1,       H, W, 3), dtype=DTYPE)
        X_dec = np.empty((n, horizon, H, W, 4), dtype=DTYPE)
        Y     = np.empty((n, horizon, H, W, 1), dtype=DTYPE)
        return X_enc, X_dec, Y

    X_enc_train, X_dec_train, Y_train = alloc(n_train)
    X_enc_val,   X_dec_val,   Y_val   = alloc(n_val)
    X_enc_test,  X_dec_test,  Y_test  = alloc(n_test)

    for i in range(n_samples):
        t = i
        wt0   = WT[t, :, :, None]                          
        x_enc = np.concatenate([wt0[None], Z_enc, M_enc], axis=-1)  # (1, H, W, 3)

        pp_fut  = PP[t+1:t+1+horizon,  :, :, None]         
        evt_fut = EVT[t+1:t+1+horizon, :, :, None]         
        x_dec   = np.concatenate([pp_fut, evt_fut, Z_seq, M_seq], axis=-1)  # (horizon, H, W, 4)

        wt_future = WT[t+1:t+1+horizon, :, :, None]        
        wt_init   = WT[t, :, :, None][None]                 
        y         = wt_future - wt_init                 # DWT: (horizon, H, W, 1)

        if i < n_train:
            X_enc_train[i] = x_enc
            X_dec_train[i] = x_dec
            Y_train[i]     = y
        elif i < n_train + n_val:
            j = i - n_train
            X_enc_val[j] = x_enc
            X_dec_val[j] = x_dec
            Y_val[j]     = y
        else:
            k = i - n_train - n_val
            X_enc_test[k] = x_enc
            X_dec_test[k] = x_dec
            Y_test[k]     = y

    return (X_enc_train, X_dec_train, Y_train), \
           (X_enc_val,   X_dec_val,   Y_val), \
           (X_enc_test,  X_dec_test,  Y_test)


def compute_stats(X_enc_train, X_dec_train, Y_train, active_mask):
    """
    Compute normalization statistics from training data.
    Separate stats are computed for absolute WT (encoder input) and DWT (target), as
    they have different distributions.

    Returns a dict with keys: muWT, sdWT, muDWT, sdDWT, muZ, sdZ, muPP, sdPP, muEVT, sdEVT.
    """
    am = np.asarray(active_mask).astype(bool)

    def stats_from(arr, mask_2d):
        if arr.ndim == 5:
            vals = arr[:, :, mask_2d, 0]
        else:
            vals = arr[:, mask_2d, 0]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return DTYPE(0.0), DTYPE(1.0)
        mu = vals.mean()
        sd = vals.std()
        if not np.isfinite(sd) or sd < 1e-6:
            sd = 1.0
        return DTYPE(mu), DTYPE(sd)

    muWT, sdWT = stats_from(X_enc_train[:, :, :, :, 0:1], am)
    muDWT, sdDWT = stats_from(Y_train, am)
    muZ, sdZ = stats_from(X_enc_train[:, :, :, :, 1:2], am)
    muPP, sdPP = stats_from(X_dec_train[:, :, :, :, 0:1], am)
    muEVT, sdEVT = stats_from(X_dec_train[:, :, :, :, 1:2], am)

    stats = {
        "muWT":  muWT,  "sdWT":  sdWT,   
        "muDWT": muDWT, "sdDWT": sdDWT,  
        "muZ":   muZ,   "sdZ":   sdZ,
        "muPP":  muPP,  "sdPP":  sdPP,
        "muEVT": muEVT, "sdEVT": sdEVT,
    }

    print("[STATS]")
    for k, v in stats.items():
        print(f"  {k}: {float(v):.6f}")

    return stats


def normalize_enc(X_enc, stats):
    """
    Normaliza encoder input (N, 1, H, W, 3).
    Canal 0: WT   → (x - muWT) / sdWT
    Canal 1: Z    → (x - muZ)  / sdZ
    Canal 2: MASK → sin cambio
    """
    Xn = X_enc.copy()
    Xn[..., 0] = (X_enc[..., 0] - stats["muWT"]) / stats["sdWT"]
    Xn[..., 1] = (X_enc[..., 1] - stats["muZ"])  / stats["sdZ"]
    return Xn.astype(DTYPE)


def normalize_dec(X_dec, stats):
    """
    Normalize decoder input (N, 30, H, W, 4).
    Channel 0: PP   → (x - muPP)  / sdPP
    Channel 1: EVT  → (x - muEVT) / sdEVT
    Channel 2: Z    → (x - muZ)   / sdZ
    Channel 3: MASK → unchanged
    """
    Xn = X_dec.copy()
    Xn[..., 0] = (X_dec[..., 0] - stats["muPP"])  / stats["sdPP"]
    Xn[..., 1] = (X_dec[..., 1] - stats["muEVT"]) / stats["sdEVT"]
    Xn[..., 2] = (X_dec[..., 2] - stats["muZ"])   / stats["sdZ"]
    return Xn.astype(DTYPE)


def normalize_Y(Y, stats):
    """
    Normalize target ΔWT (N, 30, H, W, 1) using muDWT/sdDWT.
    """
    return ((Y - stats["muDWT"]) / stats["sdDWT"]).astype(DTYPE)


def denormalize_Y(Yn, stats):
    """
    Denormalize predicted DWT back to meters.
    """
    return Yn * stats["sdDWT"] + stats["muDWT"]

# Explicit aliases used in predict_ssp.py
def normalize_deltaWT(Y, stats):
    return normalize_Y(Y, stats)

def denormalize_deltaWT(Yn, stats):
    return denormalize_Y(Yn, stats)