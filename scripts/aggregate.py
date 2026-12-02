"""
Combine the trained ensemble members.

Sites (needs scripts/train.py for all folds):
  oof_predictions.parquet      out-of-fold predictions on observation days (all folds)
  site_series_heldout.parquet  daily series of each site from the member whose test fold contains it
  metrics.csv                  NSE and r for sampling days and site means (sites with >= 10 observations)
Grid (needs scripts/inference_grid.py for all folds; skipped with --skip_grid):
  grid_annual.parquet          per cell and year: ensemble-mean TOC and DOC concentration (mg C L-1),
                               runoff (mm yr-1), TOC and DOC flux (g C m-2 yr-1) and the member SD of TOC flux
  regional_annual.csv          area-summed annual TOC and DOC flux over all valid cells (Tg C yr-1)

Daily flux is concentration (mg C L-1) times runoff (mm d-1) / 1000 (g C m-2 d-1), summed per calendar year.

Usage (from the repository root):
  PYTHONPATH=. python scripts/aggregate.py --config configs/config_base.py --save_dir results/
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from libs.utils import load_config, metrics

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/config_base.py")
p.add_argument("--save_dir", default="results/")
p.add_argument("--skip_grid", action="store_true")
args = p.parse_args()
cfg = load_config(args.config)
fdirs = sorted(glob.glob(os.path.join(args.save_dir, "fold[0-9][0-9]")))
print(f"{len(fdirs)} members")

# ---------------------------------------------------------------------------
# Sites
# ---------------------------------------------------------------------------
oof = pd.concat([pd.read_parquet(os.path.join(d, "test_predictions.parquet")) for d in fdirs], ignore_index=True)
oof.to_parquet(os.path.join(args.save_dir, "oof_predictions.parquet"), index=False)
rows = []
for t in cfg.TARGETS:
    rows.append(dict(target=t, scale="sampling day", **metrics(oof[f"OBS_{t}"], oof[f"PRE_{t}"])))
    g = oof.groupby("site_no").agg(o=(f"OBS_{t}", "mean"), p=(f"PRE_{t}", "mean"), n=(f"OBS_{t}", "count"))
    g = g[g.n >= 10]
    rows.append(dict(target=t, scale="site mean", **metrics(g.o, g.p)))
pd.DataFrame(rows).to_csv(os.path.join(args.save_dir, "metrics.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

test_fold = oof.groupby("site_no")["fold"].first()
parts = []
for d in fdirs:
    k = int(os.path.basename(d)[-2:])
    s = pd.read_parquet(os.path.join(d, "site_reconstruction.parquet"))
    keep = test_fold.index[test_fold == k]
    parts.append(s[s["site_no"].isin(keep)].assign(heldout_fold=k))
pd.concat(parts, ignore_index=True).to_parquet(os.path.join(args.save_dir, "site_series_heldout.parquet"), index=False)

# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------
if not args.skip_grid:
    meta = pd.read_csv(os.path.join(cfg.GRID_INPUT_DIR, "grid_meta.csv")).set_index("row")
    rows_g = np.load(os.path.join(fdirs[0], "grid_rows.npy"))
    for d in fdirs[1:]:
        assert (np.load(os.path.join(d, "grid_rows.npy")) == rows_g).all()
    X = np.load(os.path.join(cfg.GRID_INPUT_DIR, "X_grid_log.npy"), mmap_mode="r")
    offset = (pd.Timestamp(cfg.START_DATE) - pd.Timestamp(cfg.GRID_START_DATE)).days
    dates = pd.date_range(cfg.START_DATE, cfg.END_DATE, freq="D")
    years = dates.year.to_numpy()
    uy = np.unique(years)
    j_q, j_a = cfg.FEATURES.index("rowe"), cfg.FEATURES.index("Area")
    toc_m = [np.load(os.path.join(d, "grid_TOC.npy"), mmap_mode="r") for d in fdirs]
    doc_m = [np.load(os.path.join(d, "grid_DOC.npy"), mmap_mode="r") for d in fdirs]
    out, chunk = [], 200
    for c0 in range(0, len(rows_g), chunk):
        r = rows_g[c0:c0 + chunk]
        q = 10 ** X[r, offset:, j_q].astype(np.float64) - 1                       # runoff, mm d-1
        toc = np.stack([m[c0:c0 + len(r)] for m in toc_m]).astype(np.float64)    # (member, cell, day)
        doc = np.stack([m[c0:c0 + len(r)] for m in doc_m]).astype(np.float64)
        f_toc, f_doc = toc * q / 1000, doc * q / 1000                             # g C m-2 d-1
        ann = lambda a: np.stack([a[..., years == y].sum(-1) for y in uy], axis=-1)   # annual sums
        mean_c = lambda a: np.stack([a[..., years == y].mean(-1) for y in uy], axis=-1)
        ft, fd, ct, cd, qa = ann(f_toc), ann(f_doc), mean_c(toc), mean_c(doc), ann(q)
        for i, row in enumerate(r):
            out.append(pd.DataFrame(dict(id=meta.at[row, "id"], year=uy,
                                         C_TOC=ct[:, i].mean(0), C_DOC=cd[:, i].mean(0), runoff=qa[i],
                                         F_TOC=ft[:, i].mean(0), F_DOC=fd[:, i].mean(0),
                                         F_TOC_member_sd=ft[:, i].std(0, ddof=1))))
        print(f"{c0 + len(r)}/{len(rows_g)} cells")
    ga = pd.concat(out, ignore_index=True)
    ga.to_parquet(os.path.join(args.save_dir, "grid_annual.parquet"), index=False)
    area = (10 ** pd.Series(X[rows_g, 0, j_a].astype(np.float64), index=meta.loc[rows_g, "id"].to_numpy()) - 1) * 1e6  # m2
    ga["area"] = ga["id"].map(area)
    reg = ga.groupby("year").apply(lambda t: pd.Series(dict(TOC_Tg=(t.F_TOC * t.area).sum() * 1e-12,
                                                             DOC_Tg=(t.F_DOC * t.area).sum() * 1e-12)))
    reg.to_csv(os.path.join(args.save_dir, "regional_annual.csv"))
    print(reg.describe().round(2))
