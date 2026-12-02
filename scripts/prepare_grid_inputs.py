"""
Assemble the gridded predictors (0.25-degree cells) used for continental reconstruction.

Inputs (paths in the config): a table of cell centres, daily NetCDF files for runoff and ERA5-Land
variables, an annual land-cover table and a static-attribute table (see README for formats and units).
Daily values are taken from the nearest NetCDF grid point to each cell centre.

Output in GRID_INPUT_DIR:
  X_grid_log.npy  (n_cells, n_days, n_features) log10(x + 1) predictors from GRID_START_DATE to END_DATE;
                  gaps shorter than 100 days are linearly interpolated, cells with longer gaps are NaN
  grid_meta.csv   row, id, latitude, longitude, valid, skip_reason

Usage (from the repository root):
  PYTHONPATH=. python scripts/prepare_grid_inputs.py --config configs/config_base.py
"""
import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

from libs.utils import load_config, save_json

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/config_base.py")
args = p.parse_args()
cfg = load_config(args.config)
os.makedirs(cfg.GRID_INPUT_DIR, exist_ok=True)
MAX_GAP = 100

cells = pd.read_csv(cfg.GRID_CELLS)
n_cells = len(cells)
dates = pd.date_range(cfg.GRID_START_DATE, cfg.END_DATE, freq="D")
n_days = len(dates)


def nearest(coord, values):
    return np.abs(np.asarray(coord)[None, :] - np.asarray(values)[:, None]).argmin(axis=1)


def extract(nc_path, var):
    """(n_days, n_cells) daily series at the NetCDF grid points nearest to the cell centres."""
    with xr.open_dataset(nc_path) as ds:
        ds = ds.sel(time=slice(cfg.GRID_START_DATE, cfg.END_DATE))
        if len(ds["time"]) != n_days:
            raise ValueError(f"{nc_path}: expected {n_days} daily steps")
        ilat = nearest(ds["latitude"].values, cells["latitude"].values)
        ilon = nearest(ds["longitude"].values, cells["longitude"].values)
        return ds[var].values[:, ilat, ilon].astype(np.float32)


# Daily predictors
dyn = {"rowe": extract(cfg.GRID_DYNAMIC_NC["rowe"], "rowe")}
era5 = cfg.GRID_DYNAMIC_NC["era5"]
for v, name in [("tp", "tp"), ("t2m", "t2m"), ("pet", "hpet"), ("ssrd", "ssrd"), ("d2m", "d2m")]:
    dyn[name] = extract(era5, v)
sw = [extract(era5, v) for v in ("swvl1", "swvl2", "swvl3")]
dyn["SWC_100cm"] = (sw[0] * 7 + sw[1] * 21 + sw[2] * 72) / 100   # 0-7, 7-28 and 28-100 cm layers
del sw

# Annual land cover (values of the first available year are used for earlier years)
lc = pd.read_csv(cfg.GRID_LANDCOVER_CSV)
years = np.arange(dates.year.min(), dates.year.max() + 1)
annual = {}
for v in cfg.ANNUAL:
    t = lc.pivot(index="id", columns="year", values=v).reindex(index=cells["id"])
    t = t.reindex(columns=years).bfill(axis=1).ffill(axis=1)
    annual[v] = t.to_numpy(np.float32)
year_pos = dates.year.to_numpy() - years[0]

# Static attributes; Area is the land area of each 0.25-degree cell (km2) unless provided
static = pd.read_csv(cfg.GRID_STATIC_CSV).set_index("id").reindex(cells["id"])
if "Area" not in static.columns:
    static["Area"] = np.round(6371 ** 2 * np.radians(0.25) ** 2 * np.cos(np.radians(cells["latitude"].to_numpy())), 1)

X = np.lib.format.open_memmap(os.path.join(cfg.GRID_INPUT_DIR, "X_grid_log.npy"), mode="w+",
                              dtype=np.float32, shape=(n_cells, n_days, len(cfg.FEATURES)))
meta = []
t = np.arange(n_days)
for g in range(n_cells):
    x = np.empty((n_days, len(cfg.FEATURES)), dtype=np.float64)
    for j, f in enumerate(cfg.FEATURES):
        if f in dyn:
            x[:, j] = dyn[f][:, g]
        elif f in annual:
            x[:, j] = annual[f][g, year_pos]
        else:
            x[:, j] = static[f].iat[g]
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.log10(x + 1)
    x[~np.isfinite(x)] = np.nan
    n_nan = np.isnan(x).sum(axis=0)
    reason = ""
    if (n_nan >= MAX_GAP).any():
        reason = "missing: " + ",".join(np.array(cfg.FEATURES)[n_nan >= MAX_GAP])
    else:
        for j in np.where(n_nan > 0)[0]:
            ok = ~np.isnan(x[:, j])
            x[:, j] = np.interp(t, t[ok], x[ok, j])
    if reason:
        x[:] = np.nan
    X[g] = x.astype(np.float32)
    meta.append(dict(row=g, id=cells["id"].iat[g], latitude=cells["latitude"].iat[g],
                     longitude=cells["longitude"].iat[g], valid=not reason, skip_reason=reason))
X.flush()
pd.DataFrame(meta).to_csv(os.path.join(cfg.GRID_INPUT_DIR, "grid_meta.csv"), index=False)
save_json(dict(features=cfg.FEATURES, start=cfg.GRID_START_DATE, end=cfg.END_DATE, transform="log10(x + 1)"),
          os.path.join(cfg.GRID_INPUT_DIR, "grid_inputs_info.json"))
print(pd.DataFrame(meta)["valid"].value_counts())
