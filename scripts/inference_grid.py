"""
Daily TOC and DOC concentrations on the 0.25-degree grid from one trained ensemble member.

Outputs in <save_dir>/fold<k>/:
  grid_TOC.npy, grid_DOC.npy  (n_valid_cells, n_days) concentrations (mg C L-1) from START_DATE to END_DATE
  grid_rows.npy               rows of grid_meta.csv for the valid cells

Usage (from the repository root):
  PYTHONPATH=. python scripts/inference_grid.py --config configs/config_base.py --fold 1 --save_dir results/ --device cuda:0
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from libs.data import inverse_target
from libs.model import MultitaskLSTM
from libs.utils import load_config, predict

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/config_base.py")
p.add_argument("--fold", type=int, required=True)
p.add_argument("--save_dir", default="results/")
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
p.add_argument("--chunk", type=int, default=64, help="cells per batch")
args = p.parse_args()

cfg = load_config(args.config)
out = os.path.join(args.save_dir, f"fold{args.fold:02d}")
device = torch.device(args.device)
ck = torch.load(os.path.join(out, "model.pt"), map_location="cpu", weights_only=False)
model = MultitaskLSTM(input_size=len(ck["features"]), **ck["model"]).to(device)
model.load_state_dict(ck["state_dict"])
sc = {k: np.asarray(v) if isinstance(v, list) else v for k, v in ck["scaler"].items()}
window = ck["window"]

meta = pd.read_csv(os.path.join(cfg.GRID_INPUT_DIR, "grid_meta.csv"))
rows = meta.loc[meta["valid"], "row"].to_numpy()
X = np.load(os.path.join(cfg.GRID_INPUT_DIR, "X_grid_log.npy"), mmap_mode="r")
n_grid_days = X.shape[1]
offset = (pd.Timestamp(cfg.START_DATE) - pd.Timestamp(cfg.GRID_START_DATE)).days
n_days = n_grid_days - offset
if offset < window - 1:
    raise ValueError("GRID_START_DATE must precede START_DATE by at least WINDOW - 1 days.")

toc = np.lib.format.open_memmap(os.path.join(out, "grid_TOC.npy"), mode="w+", dtype=np.float32, shape=(len(rows), n_days))
doc = np.lib.format.open_memmap(os.path.join(out, "grid_DOC.npy"), mode="w+", dtype=np.float32, shape=(len(rows), n_days))
xm = torch.tensor(sc["x_mean"], dtype=torch.float32, device=device)
xs = torch.tensor(sc["x_std"], dtype=torch.float32, device=device)
local_end = torch.arange(offset, n_grid_days, device=device)
t0 = time.time()
for c0 in range(0, len(rows), args.chunk):
    r = rows[c0:c0 + args.chunk]
    xb = ((torch.from_numpy(np.ascontiguousarray(X[r])).to(device) - xm) / xs).reshape(-1, X.shape[2])
    ends = (torch.arange(len(r), device=device)[:, None] * n_grid_days + local_end[None, :]).reshape(-1)
    pred = inverse_target(predict(model, xb, ends, window, cfg.PRED_BATCH), sc).reshape(len(r), n_days, 2)
    toc[c0:c0 + len(r)], doc[c0:c0 + len(r)] = pred[:, :, 0], pred[:, :, 1]
    if (c0 // args.chunk) % 20 == 0:
        print(f"{c0 + len(r)}/{len(rows)} cells, {time.time() - t0:.0f} s")
toc.flush(); doc.flush()
np.save(os.path.join(out, "grid_rows.npy"), rows)
print(f"done in {(time.time() - t0) / 60:.1f} min")
