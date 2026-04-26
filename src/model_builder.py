"""
model_builder.py
ConvLSTM Encoder-Decoder (Seq2Seq) architecture for groundwater emulation.
 
Model flow:
  - Encoder: receives WT_0 (known initial state) + Z + MASK and produces
             a hidden state (h, c) representing current aquifer conditions.
  - Decoder: receives future PP + EVT + Z + MASK (30 days), initialized
             with the encoder state, and predicts DWT[1:31] in one pass
             (no autoregressive feedback).
 
Inputs:
  encoder_input : (batch, 1,       H, W, 3)  -> [WT_0, Z, MASK]
  decoder_input : (batch, horizon, H, W, 4)  -> [PP, EVT, Z, MASK]
 
Output:
  (batch, horizon, H, W, 1)  -> DWT[1:horizon+1]
 
Author: César Gómez Montecino
Year: 2026
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

def reflect_pad_5d(x, p=1):
    return tf.pad(x, [[0,0], [0,0], [p,p], [p,p], [0,0]], mode = "REFLECT")

def build_convlstm_seq2seq(height, width, active_mask, horizon=30, enc_channels=3, dec_channels=4):
    
    """
    Build the ConvLSTM Encoder-Decoder model.
 
    Parameters
    ----------
    height, width : int
        Spatial dimensions of the domain.
    active_mask : np.ndarray of shape (H, W)
        Boolean or float array defining the active aquifer cells.
    horizon : int
        Number of future timesteps to predict (default 30).
    enc_channels : int
        Number of encoder input channels (WT_0, Z, MASK = 3).
    dec_channels : int
        Number of decoder input channels (PP, EVT, Z, MASK = 4).
 
    Returns
    -------
    model : tf.keras.Model
        Compiled ConvLSTM seq2seq model.
    """

    
    # --- ENCODER ---
    enc_inp = tf.keras.Input(
        shape=(1, height, width, enc_channels),
        name="encoder_input"
    )

    x_enc = layers.Lambda(
        lambda z: reflect_pad_5d(z, p=1), name="enc_pad"
    )(enc_inp)

    _, enc_h, enc_c = layers.ConvLSTM2D(
        filters=64,
        kernel_size=(3, 3),
        padding="valid",
        return_sequences=False,
        return_state=True,
        activation="tanh",
        dropout=0.2,
        recurrent_dropout=0.1,
        name="encoder_convlstm"
    )(x_enc)

    enc_h = layers.LayerNormalization(name="enc_ln_h")(enc_h)
    enc_c = layers.LayerNormalization(name="enc_ln_c")(enc_c)

    
    # --- DECODER ---
    dec_inp = tf.keras.Input(
        shape=(horizon, height, width, dec_channels),
        name="decoder_input"
    )

    x_dec = layers.Lambda(
        lambda z: reflect_pad_5d(z, p=1), name="dec_pad"
    )(dec_inp)

    dec_out = layers.ConvLSTM2D(
        filters=64,
        kernel_size=(3, 3),
        padding="valid",
        return_sequences=True,
        return_state=False,
        activation="tanh",
        dropout=0.2,
        recurrent_dropout=0.1,
        name="decoder_convlstm"
    )(x_dec, initial_state=[enc_h, enc_c])

    dec_out = layers.LayerNormalization(name="dec_ln")(dec_out)

    # --- Output projection (Conv2D per timestep via reflect pad + valid) ---

    dec_out_pad = layers.Lambda(
        lambda z: reflect_pad_5d(z, p=1), name="out_pad"
    )(dec_out)

    out = layers.TimeDistributed(
        layers.Conv2D(1, (3, 3), padding="valid", activation="linear"),
        name="output"
    )(dec_out_pad)


    # --- MODEL ---
    model = models.Model(
        inputs=[enc_inp, dec_inp],
        outputs=out,
        name="convlstm_seq2seq"
    )

    # --- Masked loss (only active aquifer cells contribute) ---
    mask_tf = tf.constant(
        active_mask[None, None, ..., None].astype("float32")
    )  # (1, 1, H, W, 1) broadcasts over (batch, time, H, W, 1)
    denom = tf.reduce_sum(mask_tf) * float(horizon) + 1e-6

    def masked_mse(y_true, y_pred):
        err2 = tf.square(y_true - y_pred) * mask_tf
        batch = tf.cast(tf.shape(y_true)[0], tf.float32)
        return tf.reduce_sum(err2) / (denom * batch)

    def masked_rmse(y_true, y_pred):
        return tf.sqrt(masked_mse(y_true, y_pred))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4, clipnorm=1.0),
        loss=masked_mse,
        metrics=[masked_rmse]
    )

    return model
