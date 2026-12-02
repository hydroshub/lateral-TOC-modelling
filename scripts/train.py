"""
Train one cross-validation fold of the multitask LSTM and evaluate it on the held-out sites.

Outputs in <save_dir>/fold<k>/:
  model.pt                 weights, standardization statistics and settings
  history.csv              training loss and validation RMSE per epoch
  test_predictions.parquet out-of-fold predictions on observation days of the test sites
  site_reconstruction.parquet  daily predictions of this member for all sites (the paper's site-level
                           evaluation uses, for each site, the member whose test fold contains it)

Usage (from the repository root):
  PYTHONPATH=. python scripts/train.py --config configs/config_base.py --fold 1 --save_dir results/ --device cuda:0
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from libs.data import inverse_target, load_folds, load_site_arrays, standardization, window_ends
from libs.model import build_model, multitask_loss
from libs.utils import gather_windows, load_config, metrics, predict, save_json, set_seed

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/config_base.py")
p.add_argument("--fold", type=int, required=True, help="fold number, 1 to KFOLD")
p.add_argument("--save_dir", default="results/")
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

cfg = load_config(args.config)
fname = f"fold{args.fold:02d}"
out = os.path.join(args.save_dir, fname)
os.makedirs(out, exist_ok=True)
device = torch.device(args.device)
seed = cfg.SPLIT_SEED + args.fold - 1
set_seed(seed)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
t0 = time.time()
d = load_site_arrays(cfg)
site_order, n_days, y_raw = d["site_order"], d["n_days"], d["y_raw"]
scaler = standardization(d["x_log"], y_raw)
x = torch.from_numpy(((d["x_log"] - scaler["x_mean"]) / scaler["x_std"]).astype(np.float32)).to(device)
y = torch.from_numpy(((np.log10(y_raw + 1) - scaler["y_mean"]) / scaler["y_std"]).astype(np.float32)).to(device)
del d["x_log"]

pos = {s: i for i, s in enumerate(site_order)}
split = load_folds(cfg, site_order)[fname]
ends = {k: window_ends(sorted(pos[s] for s in v), n_days, cfg.WINDOW, y_raw) for k, v in split.items()}
ends_t = {k: torch.from_numpy(v).to(device) for k, v in ends.items()}
print(f"{fname}: sequences train/val/test = {len(ends['train'])}/{len(ends['val'])}/{len(ends['test'])}"
      f" ({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------------------
# Training (fixed number of epochs; validation fold only records learning curves)
# ---------------------------------------------------------------------------
model = build_model(cfg, len(cfg.FEATURES)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=cfg.TRAIN["lr"])
gen = torch.Generator().manual_seed(seed)
bs, n_train = cfg.TRAIN["batch_size"], len(ends["train"])
val_obs = y[ends_t["val"]].cpu().numpy()
history = []
for epoch in range(1, cfg.TRAIN["epochs"] + 1):
    te = time.time()
    model.train()
    perm = torch.randperm(n_train, generator=gen).to(device)
    total, nb = 0.0, 0
    for s in range(0, n_train, bs):
        idx = ends_t["train"][perm[s:s + bs]]
        pred_toc, pred_doc = model(gather_windows(x, idx, cfg.WINDOW))
        loss = multitask_loss(pred_toc, pred_doc, y[idx, 0], y[idx, 1], cfg.TRAIN["penalty_weight"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.item()
        nb += 1
    pv = predict(model, x, ends_t["val"], cfg.WINDOW, cfg.PRED_BATCH)
    rmse = [float(np.sqrt(np.nanmean((pv[:, j] - val_obs[:, j]) ** 2))) for j in range(2)]
    history.append(dict(epoch=epoch, train_loss=total / nb, val_rmse_toc=rmse[0], val_rmse_doc=rmse[1],
                        val_doc_above_toc=float(np.mean(pv[:, 1] > pv[:, 0]))))
    print(f"epoch {epoch:3d}  loss {total / nb:.4f}  val RMSE TOC {rmse[0]:.4f} DOC {rmse[1]:.4f}  {time.time() - te:.0f} s")
pd.DataFrame(history).to_csv(os.path.join(out, "history.csv"), index=False)
torch.save(dict(state_dict=model.state_dict(), features=cfg.FEATURES, window=cfg.WINDOW, model=cfg.MODEL,
                scaler={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in scaler.items()},
                fold=args.fold, seed=seed, sites=split), os.path.join(out, "model.pt"))

# ---------------------------------------------------------------------------
# Out-of-fold evaluation and site reconstruction
# ---------------------------------------------------------------------------
e = ends["test"]
pt = inverse_target(predict(model, x, ends_t["test"], cfg.WINDOW, cfg.PRED_BATCH), scaler)
test = pd.DataFrame({"site_no": np.array(site_order, dtype=object)[e // n_days], "date": d["dates"][e % n_days],
                     "fold": args.fold, "OBS_TOC": y_raw[e, 0], "OBS_DOC": y_raw[e, 1],
                     "PRE_TOC": pt[:, 0], "PRE_DOC": pt[:, 1]})
test.to_parquet(os.path.join(out, "test_predictions.parquet"), index=False)
print("test TOC", metrics(test.OBS_TOC, test.PRE_TOC))
print("test DOC", metrics(test.OBS_DOC, test.PRE_DOC))

e_all = window_ends(np.arange(len(site_order)), n_days, cfg.WINDOW)
pa_ = inverse_target(predict(model, x, torch.from_numpy(e_all).to(device), cfg.WINDOW, cfg.PRED_BATCH), scaler)
pd.DataFrame({"site_no": pd.Categorical.from_codes(e_all // n_days, categories=site_order),
              "date": d["dates"][e_all % n_days],
              "PRE_TOC": pa_[:, 0].astype(np.float32), "PRE_DOC": pa_[:, 1].astype(np.float32)}
             ).to_parquet(os.path.join(out, "site_reconstruction.parquet"), index=False)
save_json(dict(fold=args.fold, seed=seed, minutes=round((time.time() - t0) / 60, 1)), os.path.join(out, "done.json"))
print(f"done in {(time.time() - t0) / 60:.1f} min")
