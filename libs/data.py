"""Loading and preparing site and grid data for the multitask LSTM."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


# ---------------------------------------------------------------------------
# Observation screening
# ---------------------------------------------------------------------------
def _iqr_per_site(df, col):
    g = df.groupby("site_no")[col]
    q1, q3 = g.transform(lambda s: s.quantile(0.25)), g.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    out = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
    df.loc[out, col] = np.nan
    return df


def screen_observations(df, screening, toc="TOC", doc="DOC"):
    """Screening used in the paper: per-site IQR (TOC, then DOC), upper limit, and TOC >= DOC.

    Returns the screened frame and a table of remaining observation counts after each step.
    """
    df = df.copy()
    log = [("raw", df[toc].notna().sum(), df[doc].notna().sum())]
    if screening.get("iqr_per_site", True):
        df = _iqr_per_site(df, toc)
        log.append(("iqr_TOC", df[toc].notna().sum(), df[doc].notna().sum()))
        df = _iqr_per_site(df, doc)
        log.append(("iqr_DOC", df[toc].notna().sum(), df[doc].notna().sum()))
    vmax = screening.get("max_concentration")
    if vmax is not None:
        df.loc[df[toc] > vmax, toc] = np.nan
        df.loc[df[doc] > vmax, doc] = np.nan
        log.append(("max_concentration", df[toc].notna().sum(), df[doc].notna().sum()))
    if screening.get("remove_doc_above_toc", True):
        df.loc[df[doc] > df[toc], doc] = np.nan
        log.append(("doc_above_toc", df[toc].notna().sum(), df[doc].notna().sum()))
    return df, pd.DataFrame(log, columns=["step", "n_TOC", "n_DOC"])


# ---------------------------------------------------------------------------
# Site arrays
# ---------------------------------------------------------------------------
def load_site_arrays(cfg):
    """Return a dict with site order, dates, log10(x+1) predictors (n_sites*n_days, F) and raw targets.

    Every site must have a complete daily record from START_DATE to END_DATE.
    """
    dates = pd.date_range(cfg.START_DATE, cfg.END_DATE, freq="D")
    sites = pd.read_parquet(cfg.SITE_INFO)
    if cfg.USE_SCREENED_COLUMNS:
        cols = ["date", "site_no"] + cfg.TARGETS + cfg.FEATURES
        df = pd.read_parquet(cfg.SITE_DATA, columns=cols)
    else:
        raw = [f"{t}_raw" for t in cfg.TARGETS]
        df = pd.read_parquet(cfg.SITE_DATA, columns=["date", "site_no"] + raw + cfg.FEATURES)
        df = df.rename(columns=dict(zip(raw, cfg.TARGETS)))
        df, log = screen_observations(df, cfg.SCREENING)
        print(log.to_string(index=False))
    site_order = sites["site_no"].tolist()
    pos = pd.Series(np.arange(len(site_order)), index=site_order)
    df = df[df["site_no"].isin(site_order)]
    df = df.assign(_s=df["site_no"].map(pos)).sort_values(["_s", "date"], kind="stable")
    n_sites, n_days = len(site_order), len(dates)
    if len(df) != n_sites * n_days:
        raise ValueError("Each site needs a complete daily record from START_DATE to END_DATE.")
    with np.errstate(invalid="ignore", divide="ignore"):
        x_log = np.log10(df[cfg.FEATURES].to_numpy(np.float64) + 1)
    y_raw = df[cfg.TARGETS].to_numpy(np.float64)
    if not np.isfinite(x_log).all():
        raise ValueError("Site predictors contain non-finite values after log10(x + 1).")
    return dict(site_order=site_order, dates=dates, n_days=n_days, x_log=x_log, y_raw=y_raw)


def standardization(x_log, y_raw):
    """Mean and SD of log10(x+1) predictors (per feature, ddof=1) and of TOC and DOC pooled (ddof=0).

    As in the paper, statistics are computed from all sites and shared by all folds.
    """
    x_mean = x_log.mean(axis=0)
    x_std = x_log.std(axis=0, ddof=1)
    x_std = np.where(x_std == 0, 1.0, x_std)
    y_log = np.log10(y_raw + 1)
    y_mean = float(np.nanmean(y_log))
    y_std = float(np.nanstd(y_log))
    return dict(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std)


def inverse_target(z, scaler):
    """Standardized log10(x+1) -> concentration (mg C L-1)."""
    return 10 ** (np.asarray(z, dtype=np.float64) * scaler["y_std"] + scaler["y_mean"]) - 1


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------
def make_folds(site_order, kfold=10, seed=971207):
    """Rotating 8:1:1 split: test = group k, validation = group k+1, training = remaining groups."""
    groups = [idx.tolist() for _, idx in KFold(n_splits=kfold, shuffle=True, random_state=seed).split(site_order)]
    folds = {}
    for k in range(kfold):
        test, val = groups[k], groups[(k + 1) % kfold]
        train = sorted(set(range(len(site_order))) - set(test) - set(val))
        folds[f"fold{k + 1:02d}"] = {r: [site_order[i] for i in ix] for r, ix in
                                     (("test", test), ("val", val), ("train", train))}
    return folds


def load_folds(cfg, site_order):
    if cfg.FOLDS:
        with open(cfg.FOLDS) as f:
            return json.load(f)
    return make_folds(site_order, cfg.KFOLD, cfg.SPLIT_SEED)


def window_ends(site_idx, n_days, window, y_raw=None):
    """Global row index of the last day of each input sequence for the given sites.

    With y_raw, only sequences ending on a day with an observed TOC or DOC value are kept.
    """
    local = np.arange(window - 1, n_days)
    ends = (np.asarray(site_idx)[:, None] * n_days + local[None, :]).ravel()
    if y_raw is not None:
        ends = ends[np.isfinite(y_raw[ends]).any(axis=1)]
    return ends
