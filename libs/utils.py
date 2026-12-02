"""Sequence batching, inference, evaluation metrics and small helpers."""
import json
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gather_windows(x, ends, window):
    """x: (rows, F) tensor; ends: (B,) row index of the last day -> (B, window, F)."""
    offsets = torch.arange(-window + 1, 1, device=x.device)
    return x[ends[:, None] + offsets]


@torch.inference_mode()
def predict(model, x, ends, window, batch_size=16384):
    """Standardized predictions (n, 2) for TOC and DOC at the given sequence ends."""
    model.eval()
    out = np.empty((len(ends), 2), dtype=np.float32)
    for s in range(0, len(ends), batch_size):
        idx = ends[s:s + batch_size]
        toc, doc = model(gather_windows(x, idx, window))
        out[s:s + len(idx), 0] = toc.squeeze(1).float().cpu().numpy()
        out[s:s + len(idx), 1] = doc.squeeze(1).float().cpu().numpy()
    return out


def metrics(obs, pred):
    """Pearson r, NSE, RMSE and percent bias over pairs where both values are available."""
    obs, pred = np.asarray(obs, float).ravel(), np.asarray(pred, float).ravel()
    ok = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[ok], pred[ok]
    if len(o) < 2:
        return dict(r=np.nan, NSE=np.nan, RMSE=np.nan, PBIAS=np.nan, n=int(len(o)))
    return dict(r=float(np.corrcoef(o, p)[0, 1]),
                NSE=float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)),
                RMSE=float(np.sqrt(np.mean((o - p) ** 2))),
                PBIAS=float(np.sum(o - p) * 100 / np.sum(o)),
                n=int(len(o)))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_config(path):
    """Load a Python config file as a module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg
