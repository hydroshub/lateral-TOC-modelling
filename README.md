# Hydroclimate controls when riverine organic carbon transport matters for terrestrial carbon accounting

Code for the multitask long short-term memory (LSTM) model used to reconstruct daily riverine total organic carbon (TOC) and dissolved organic carbon (DOC) concentrations and TOC flux across the contiguous United States (1984–2023, 0.25°), as described in:

> Chen, S., et al. Hydroclimate controls when riverine organic carbon transport matters for terrestrial carbon accounting. *Global Biogeochemical Cycles* (under review).

- **Multitask learning.** Shared LSTM layers and separate TOC and DOC output heads let DOC observations inform TOC predictions at sites and times without TOC measurements.
- **Consistency penalty.** The training loss penalizes predicted DOC exceeding predicted TOC.
- **Site-to-grid transfer.** Models trained on watershed-averaged predictors and outlet observations are applied to predictors of individual 0.25° cells; flux is concentration multiplied by locally generated runoff.

## Directory structure

```
configs/
  config_base.py            all settings (commented); paths to edit
libs/
  model.py                  MultitaskLSTM and the training loss
  data.py                   site data loading, observation screening, standardization, folds
  utils.py                  sequence batching, inference, metrics, helpers
scripts/
  train.py                  train one cross-validation fold; out-of-fold and site predictions
  prepare_grid_inputs.py    assemble the gridded predictors
  inference_grid.py         daily grid concentrations from one trained member
  aggregate.py              ensemble metrics, held-out site series, annual grid flux
```

## Requirements

See `requirements.txt` and install with `pip install -r requirements.txt`. For GPU training, install a PyTorch build matching your CUDA version. Training one fold takes a few minutes on a single A100 GPU; inference also runs on CPU.

## Data

The reconstructed monthly and annual TOC products are publicly available at [https://doi.org/10.5281/zenodo.18203738](https://doi.org/10.5281/zenodo.18203738). Gridded predictors are derived from public datasets (GloFAS, ERA5-Land, NLCD, SoilGrids, HydroATLAS, canopy height and biomass carbon); see the paper for sources.

## Running

Run from the repository root with `PYTHONPATH=.` so that `libs/` is importable. First copy `configs/config_base.py` to a new file and set the data paths.

Set these paths in your configuration before training.

- `SITE_DATA` points to a local Parquet file with daily site predictors and TOC and DOC observations.
- `SITE_INFO` points to a local Parquet file with the site list and its `site_no` column.
- `FOLDS` points to a JSON file with the cross-validation splits. Set it to `None` to generate splits using `KFOLD` and `SPLIT_SEED`.

Train the ten ensemble members (each fold is the test set once):

```bash
for k in $(seq 1 10); do
  PYTHONPATH=. python scripts/train.py --config configs/config_myrun.py --fold $k --save_dir results/ --device cuda:0
done
```

Reconstruct the grid and combine the members:

```bash
PYTHONPATH=. python scripts/prepare_grid_inputs.py --config configs/config_myrun.py
for k in $(seq 1 10); do
  PYTHONPATH=. python scripts/inference_grid.py --config configs/config_myrun.py --fold $k --save_dir results/ --device cuda:0
done
PYTHONPATH=. python scripts/aggregate.py --config configs/config_myrun.py --save_dir results/
```

`aggregate.py --skip_grid` evaluates the site predictions only. With the data and settings used in the paper, out-of-fold skill should be close to that reported in the paper (TOC: NSE ≈ 0.65 for site means and ≈ 0.48 for sampling days); small differences can arise from non-deterministic GPU operations.

## Configuration

All settings live in `configs/config_base.py`. To create an experiment, add a file that imports it and overrides only what differs:

```python
from configs.config_base import *
SITE_DATA = "/path/to/site_data.parquet"
WINDOW = 180
```

Main settings used in the paper:
- **Inputs.** 25 predictors; input sequences of 90 days; predictors and targets are transformed as log10(x + 1) and standardized with statistics from all sites (TOC and DOC share the target statistics).
- **Model.** Two LSTM layers of 128 units, dropout 0.2, and task heads of 64 units.
- **Training.** Adam with a constant learning rate of 0.001, batch size 256, 50 epochs, and a consistency-penalty weight of 1.
- **Cross-validation.** Site-based 10-fold with rotating test, validation and training folds (1:1:8); site split seed 971207, and training seed 971207 + fold − 1.
- **Screening.** Per-site IQR outlier removal (TOC, then DOC), values above 100 mg C L⁻¹ removed, and DOC removed where it exceeds same-day TOC. `USE_SCREENED_COLUMNS = False` repeats the screening from the raw columns.

## Gridded inputs

`prepare_grid_inputs.py` expects:
- `GRID_CELLS`: a CSV with `id`, `latitude` and `longitude` of the cell centres.
- Daily NetCDF files (dimensions `time`, `latitude`, `longitude`), sampled at the nearest grid point:
  - GloFAS runoff (`rowe`);
  - ERA5-Land `tp`, `t2m`, `ssrd`, `d2m`, `swvl1`–`swvl3` and potential evapotranspiration `pet`.
- An annual land-cover table with `id`, `year` and the five land-cover fractions.
- A static table with `id` and the static predictors listed in the config.

All grid inputs must use the same units as the site dataset. No unit conversion is applied.

## Citation

If you use this code, please cite the paper above and the [Zenodo archive of this GitHub repository (10.5281/zenodo.18207214)](https://doi.org/10.5281/zenodo.18207214).

## License

This code is released under the MIT License. See [LICENSE](LICENSE).
