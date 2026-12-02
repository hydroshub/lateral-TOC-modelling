"""
Base configuration for the multitask LSTM reconstruction of riverine TOC and DOC.

This file is the authoritative, commented source of all settings used in the paper.
To create an experiment, add a new file (e.g. configs/config_myexperiment.py) that does
`from configs.config_base import *` and overrides only what differs.
"""

# ---------------------------------------------------------------------------
# Paths (edit these)
# ---------------------------------------------------------------------------
SITE_DATA = "/path/to/site_modeling_dataset/site_daily_data.parquet"
SITE_INFO = "/path/to/site_modeling_dataset/sites.parquet"
# Fold assignment used in the paper. Set to None to regenerate it with KFold(KFOLD, SPLIT_SEED).
FOLDS = "/path/to/site_modeling_dataset/folds.json"

# Sources for the gridded predictors (only needed for grid inference; see README)
GRID_CELLS = "/path/to/grid/grid_cells.csv"            # columns: id, latitude, longitude
GRID_DYNAMIC_NC = {                                    # daily NetCDF files on a lat/lon grid
    "rowe": "/path/to/grid/glofas_runoff.nc",           # GloFAS total runoff (mm d-1)
    "era5": "/path/to/grid/era5land_daily.nc",          # ERA5-Land tp, t2m, ssrd, d2m, swvl1-3; PET as 'pet'
}
GRID_LANDCOVER_CSV = "/path/to/grid/landcover_annual.csv"  # columns: id, year, wetland, urban, forest, cropland, grassland
GRID_STATIC_CSV = "/path/to/grid/static_attributes.csv"    # columns: id + STATIC predictors listed below

# Output directories (relative to the repository root)
OUTPUT_DIR = "results/"
GRID_INPUT_DIR = "results/grid_inputs/"

# ---------------------------------------------------------------------------
# Predictors and targets
# ---------------------------------------------------------------------------
# 25 predictors averaged over each site's contributing area (sites) or each 0.25-degree cell (grid).
# Units follow the site dataset (see the dataset README); air and dewpoint temperatures are in kelvin.
DYNAMIC = [
    "rowe",        # total runoff (GloFAS)
    "tp",          # precipitation (ERA5-Land)
    "t2m",         # 2-m air temperature (ERA5-Land)
    "hpet",        # potential evapotranspiration (ERA5-Land based)
    "SWC_100cm",   # soil water content, 0-100 cm, thickness-weighted (ERA5-Land)
    "ssrd",        # surface solar radiation downwards (ERA5-Land)
    "d2m",         # 2-m dewpoint temperature (ERA5-Land)
]
ANNUAL = ["wetland", "urban", "forest", "cropland", "grassland"]   # land-cover fractions (NLCD annual)
STATIC = [
    "Elevation", "Slope",                      # HydroATLAS
    "Tree_height_watershed",                   # canopy height
    "bdod", "clay", "sand", "silt", "nitrogen", "phh2o", "soc",   # SoilGrids, 0-30 cm thickness-weighted
    "agb", "bgb",                              # above- and belowground biomass carbon
    "Area",                                    # contributing area (sites) or cell land area (grid), km2
]
# Order of the input vector (must match the trained models)
FEATURES = ["rowe", "tp", "t2m", "hpet", "SWC_100cm", "ssrd", "d2m",
            "Elevation", "Slope", "wetland", "urban", "forest", "cropland", "grassland",
            "Tree_height_watershed", "bdod", "clay", "sand", "silt", "nitrogen", "phh2o", "soc",
            "agb", "bgb", "Area"]
TARGETS = ["TOC", "DOC"]       # mg C L-1

# ---------------------------------------------------------------------------
# Period and input sequence
# ---------------------------------------------------------------------------
START_DATE = "1984-01-01"
END_DATE = "2023-12-31"
GRID_START_DATE = "1983-01-01"   # one extra year of grid inputs to fill the first input sequence
WINDOW = 90                      # days of predictors used to predict the final day

# ---------------------------------------------------------------------------
# Observation screening
# ---------------------------------------------------------------------------
SCREENING = dict(
    iqr_per_site=True,          # remove values outside Q1 - 1.5 IQR to Q3 + 1.5 IQR, per site (TOC, then DOC)
    max_concentration=100.0,    # remove TOC or DOC above this value (mg C L-1)
    remove_doc_above_toc=True,  # set DOC to missing where DOC exceeds same-day TOC
)
USE_SCREENED_COLUMNS = True     # True: use the screened columns; False: screen the raw columns here

# ---------------------------------------------------------------------------
# Cross-validation, model and training
# ---------------------------------------------------------------------------
KFOLD = 10
SPLIT_SEED = 971207              # site split; training seed of fold k (1-10) is SPLIT_SEED + k - 1
# Rotating 8:1:1 split: fold k is the test set, fold k+1 the validation set (learning curves only),
# and the remaining eight folds are used for weight fitting.

MODEL = dict(
    num_lstm_layers=2,
    lstm_neurons=128,
    fc_neurons=64,               # units of each task-specific head
    dropout=0.2,
)
TRAIN = dict(
    lr=1e-3,                     # Adam, constant learning rate
    batch_size=256,
    epochs=50,                   # fixed number of epochs
    penalty_weight=1.0,          # weight of the TOC >= DOC consistency penalty
)
# Standardization statistics of log10(x + 1) predictors and targets are computed from all sites
# and shared by all folds, as in the paper (TOC and DOC share one set of target statistics).
PRED_BATCH = 16384               # sequences per batch at inference
