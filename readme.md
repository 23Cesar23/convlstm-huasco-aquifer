# ConvLSTM Seq2Seq Emulator — Huasco Aquifer

A deep learning emulator of the MODFLOW groundwater model for the Huasco aquifer (Chile), based on a ConvLSTM Encoder-Decoder (Seq2Seq) architecture. The model predicts spatially distributed water table changes (ΔWT) over 30-day windows and is used to generate climate projections under SSP2-4.5 and SSP5-8.5 scenarios through 2100.

Developed as part of a Master's thesis at Universidad Diego Portales (UDP).

---

## Model Overview

The model follows a Seq2Seq design with two components:

- **Encoder**: receives the known initial water table (WT₀), terrain elevation (Z), and the active domain mask (MASK), and produces a hidden state (h, c) representing current aquifer conditions.
- **Decoder**: receives future precipitation (PP) and evapotranspiration (EVT) forcing for the next 30 days, initialized with the encoder state, and predicts ΔWT[1:31] in a single forward pass (no autoregressive feedback during training).

The model is trained to predict **ΔWT** (water table change relative to the initial day), which is then accumulated during autoregressive rollout:

```
WT[t+30] = WT[t] + ΔWT_predicted[-1]
```

---

## Repository Structure

```
├── src/
│   ├── __init__.py
│   ├── data_utils.py       # Data loading, window construction, normalization
│   ├── model_builder.py    # ConvLSTM Seq2Seq architecture
├── train.py                # Model training
├── evaluate.py             # Test set evaluation and figures
├── predict_ssp.py          # Autoregressive rollout 2008–2100 (SSP2-4.5 / SSP5-8.5)
├── plot_ssp.py             # Regenerate projection figures from saved .npy arrays
└── README.md
```

---

## Data Requirements

The scripts expect the following data files, which are **not included** in this repository due to their size. Place them in the directory structure shown below relative to the project root:

```
data/
├── processed/
│   ├── heads/
│   │   └── WT_1999_2008.npy            # Historical water table (nt, H, W)
│   └── metadata/
│       ├── PP_1999_2008_distributed.npy # Precipitation (nt, H, W)
│       ├── EVT_1999_2008_distributed.npy# Evapotranspiration (nt, H, W)
│       ├── Z.npy                        # Terrain elevation (H, W)
│       └── active_mask.npy              # Active aquifer domain (H, W)

data_proyecciones/
└── data/
    ├── active_mask.npy
    ├── Z.npy
    ├── WT_1999_2008.npy
    └── maps_npy/
        ├── PP_map_SSP245.npy
        ├── EVT_map_SSP245.npy
        ├── PP_map_SSP585.npy
        └── EVT_map_SSP585.npy
```

The spatial domain covers the Huasco aquifer on a **270×253** grid with **19,609 active cells**.

---

## Installation

Python 3.9+ is recommended. Install dependencies with:

```bash
pip install numpy tensorflow matplotlib
```

---

## Usage

Run the scripts in the following order:

**1. Train the model**
```bash
python train.py
```
Outputs saved to `runs/seq2seq_delta_v2/`.

**2. Evaluate on the test set**
```bash
python evaluate.py
```
Generates metrics (`metrics.txt`) and figures in `runs/seq2seq_delta_v2/figures/`.

**3. Run SSP projections (2008–2100)**
```bash
python predict_ssp.py
```
Generates WT time series and spatial maps for SSP2-4.5 and SSP5-8.5 in `runs/seq2seq_delta_v2/ssp_projections/`.

**4. Regenerate projection figures**
```bash
python plot_ssp.py
```
Reproduces all projection figures from the saved `.npy` arrays without rerunning the rollout.

---

## Results

The model was trained on daily MODFLOW outputs for the period 1999–2008 and evaluated on a held-out test set, achieving:

| Metric | Value |
|--------|-------|
| R²     | ≈ 0.99996 |
| KGE    | ≈ 0.999891 |
| RMSE   | < 0.01 m |

---

## Author

**César Gómez Montecino**
Master's student — Universidad Diego Portales (UDP)
Thesis: *Groundwater emulation using ConvLSTM Seq2Seq for the Huasco aquifer under climate change scenarios*