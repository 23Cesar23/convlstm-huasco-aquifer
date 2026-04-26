"""
train.py
Training script for the ConvLSTM Encoder-Decoder (Seq2Seq) model — DWT formulation.

Model flow:
  - Encoder receives WT_0 (initial state) + Z + MASK
  - Decoder receives PP + EVT + Z + MASK for the next 30 days
  - Output: DWT[1:31] = WT[1:31] - WT[0]  (cumulative change from initial day)

Rollout update rule:
  WT[t+30] = WT[t] + DWT_predicted[-1]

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
import gc

tf.config.threading.set_intra_op_parallelism_threads(N_THREADS)
tf.config.threading.set_inter_op_parallelism_threads(2)

from src.data_utils import (
    build_dataset, load_data,
    compute_stats,
    normalize_enc, normalize_dec, normalize_Y
)
from src.model_builder import build_convlstm_seq2seq


# --- Paths ---
BASE_DIR  = Path(__file__).resolve().parents[1]
SAVE_PATH = BASE_DIR / "runs" / "seq2seq_delta_v2"
SAVE_PATH.mkdir(parents=True, exist_ok=True)

ACTIVE_MASK_PATH = BASE_DIR / "data" / "processed" / "metadata" / "active_mask.npy"


# --- Validation utilities ---
def die_if_bad(name, A):
    """Raise ValueError if array contains NaN or Inf values."""
    A = np.asarray(A)
    if np.isnan(A).any() or np.isinf(A).any():
        n_nan = int(np.isnan(A).sum())
        n_inf = int(np.isinf(A).sum())
        raise ValueError(f"[BAD] {name}: nan={n_nan} inf={n_inf}")


def chk(name, A):
    """Print shape, dtype and basic statistics of an array."""
    A = np.asarray(A)
    print(f"{name}: shape={A.shape} dtype={A.dtype} "
          f"nan={np.isnan(A).any()} inf={np.isinf(A).any()} "
          f"min/max={np.nanmin(A):.4f}/{np.nanmax(A):.4f}")


# --- Load data ---
WT, PP, EVT, Z = load_data(BASE_DIR)
active_mask = np.load(ACTIVE_MASK_PATH).astype(np.float32)
am     = active_mask.astype(bool)
inv_am = ~am

# --- Build dataset ---
print("[INFO] Building DWT dataset (horizon=30)...")
(X_enc_train, X_dec_train, Y_train), \
(X_enc_val,   X_dec_val,   Y_val), \
(X_enc_test,  X_dec_test,  Y_test) = build_dataset(
    WT, PP, EVT, Z,
    active_mask=active_mask,
    horizon=30
)

print("X_enc_train:", X_enc_train.shape)
print("X_dec_train:", X_dec_train.shape)
print("Y_train:    ", Y_train.shape)


# --- NaN fixing ---
def fix_nan_delta(arr, am, inv_am):
    """
    Fill NaN values in a DWT array (N, T, H, W, 1).
    Inactive cells -> 0.0; NaN within active cells -> 0.0 (neutral delta).
    """
    arr[:, :, inv_am, 0] = 0.0
    inside = arr[:, :, am, 0]
    arr[:, :, am, 0] = np.where(np.isfinite(inside), inside, 0.0)
    return arr


def fix_nan_enc_wt(arr, am, inv_am, fill):
    """
    Fill NaN values in encoder WT channel (N, 1, H, W, 3), channel 0 only.
    Inactive cells -> 0.0; NaN within active cells -> fill value.
    """
    arr[:, :, inv_am, 0] = 0.0
    inside = arr[:, :, am, 0]
    arr[:, :, am, 0] = np.where(np.isfinite(inside), inside, fill)
    return arr


vals_active = X_enc_train[:, :, am, 0]
vals_active = vals_active[np.isfinite(vals_active)]
fill_wt = float(vals_active.mean()) if vals_active.size > 0 else 0.0
print(f"[INFO] Encoder WT fill value: {fill_wt:.4f}")

Y_train = fix_nan_delta(Y_train, am, inv_am)
Y_val   = fix_nan_delta(Y_val,   am, inv_am)
Y_test  = fix_nan_delta(Y_test,  am, inv_am)

X_enc_train = fix_nan_enc_wt(X_enc_train, am, inv_am, fill_wt)
X_enc_val   = fix_nan_enc_wt(X_enc_val,   am, inv_am, fill_wt)
X_enc_test  = fix_nan_enc_wt(X_enc_test,  am, inv_am, fill_wt)

die_if_bad("Y_train",     Y_train)
die_if_bad("Y_val",       Y_val)
die_if_bad("X_enc_train", X_enc_train)

# --- Normalization stats ---
stats = compute_stats(X_enc_train, X_dec_train, Y_train, active_mask)
np.save(SAVE_PATH / "stats.npy", stats)

print(f"[INFO] muDWT={stats['muDWT']:.4f}  sdDWT={stats['sdDWT']:.4f}")
print(f"[INFO] muWT={stats['muWT']:.4f}    sdWT={stats['sdWT']:.4f}")

# --- Normalize and free memory ---
X_enc_train_n = normalize_enc(X_enc_train, stats); del X_enc_train; gc.collect()
X_enc_val_n   = normalize_enc(X_enc_val,   stats); del X_enc_val;   gc.collect()
X_enc_test_n  = normalize_enc(X_enc_test,  stats); del X_enc_test;  gc.collect()

X_dec_train_n = normalize_dec(X_dec_train, stats); del X_dec_train; gc.collect()
X_dec_val_n   = normalize_dec(X_dec_val,   stats); del X_dec_val;   gc.collect()
X_dec_test_n  = normalize_dec(X_dec_test,  stats); del X_dec_test;  gc.collect()

Y_train_n = normalize_Y(Y_train, stats); del Y_train; gc.collect()
Y_val_n   = normalize_Y(Y_val,   stats); del Y_val;   gc.collect()
Y_test_n  = normalize_Y(Y_test,  stats); del Y_test;  gc.collect()

for name, arr in [("X_enc_train_n", X_enc_train_n),
                  ("X_dec_train_n", X_dec_train_n),
                  ("Y_train_n",     Y_train_n),
                  ("X_enc_val_n",   X_enc_val_n),
                  ("X_dec_val_n",   X_dec_val_n),
                  ("Y_val_n",       Y_val_n)]:
    np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    die_if_bad(name, arr)
    chk(name, arr)

# --- Build model ---
_, _, height, width, _ = X_enc_train_n.shape
model = build_convlstm_seq2seq(
    height=height,
    width=width,
    active_mask=active_mask,
    horizon=30,
    enc_channels=3,
    dec_channels=4
)
model.summary()

# --- tf.data pipeline ---
BATCH = 8
train_ds = tf.data.Dataset.from_tensor_slices(
    ((X_enc_train_n, X_dec_train_n), Y_train_n)
).shuffle(500).batch(BATCH).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices(
    ((X_enc_val_n, X_dec_val_n), Y_val_n)
).batch(BATCH).prefetch(tf.data.AUTOTUNE)

# --- Callbacks ---
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        min_delta=1e-4
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        min_delta=1e-4
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(SAVE_PATH / "best_model.h5"),
        monitor="val_loss",
        save_best_only=True
    ),
]

# --- Training ---
print("[INFO] Starting training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=60,
    callbacks=callbacks,
    verbose=1
)

# --- Save model and results ---
model.save(str(SAVE_PATH / "convlstm_seq2seq_delta.h5"))
np.save(SAVE_PATH / "history.npy", history.history)

print("[INFO] Evaluating on test set...")
test_ds = tf.data.Dataset.from_tensor_slices(
    ((X_enc_test_n, X_dec_test_n), Y_test_n)
).batch(BATCH)

test_results = model.evaluate(test_ds, verbose=1)
np.save(SAVE_PATH / "test_results.npy", test_results)
print(f"[OK] Test loss: {test_results[0]:.6f} | Test RMSE: {test_results[1]:.6f}")
print(f"[OK] RMSE in meters: {test_results[1] * stats['sdDWT']:.4f} m")
print("[OK] Model saved to:", SAVE_PATH)