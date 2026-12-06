#!/usr/bin/env python3
"""Multi-head MLP (PyTorch, CUDA) for GOP R-D/VMAF prediction (PRD §17).

Shared trunk + 3 heads (log bits/frame, vmaf_mean, vmaf_p05). Standardized
inputs/targets. Saves a bundle compatible with allocate.py (joblib):
{"cols", "models": {head: MLPHead}, "eval": {...}, "backend": "mlp"}.

Usage: train_mlp.py dataset/*.jsonl [--out models/model_mlp.joblib] [--epochs 400]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fvec
import joblib
import mlp
import numpy as np
import torch
import torch.nn as nn

DEV = mlp.DEV
Net = mlp.Net
MLPHead = mlp.MLPHead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="+")
    ap.add_argument("--out", default="/dd2/andrei/pertitle/models/model_mlp.joblib")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    rows = []
    for p in a.dataset:
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"{len(rows)} rows, device {DEV}")

    X = np.array([fvec.gop_x(r["crf"], r["features"]) for r in rows], dtype=np.float32)
    yb = np.array([math.log(r["labels"]["bits"] / r["frames"]) for r in rows], dtype=np.float32)
    yv = np.array([r["labels"]["vmaf_mean"] for r in rows], dtype=np.float32)
    yp = np.array([r["labels"]["vmaf_p05"] for r in rows], dtype=np.float32)
    groups = np.array([f"{r['clip']}#{r['gop']}" for r in rows])

    # GOP-grouped split (whole curve per side)
    ug = sorted(set(groups))
    rng = np.random.RandomState(a.seed)
    rng.shuffle(ug)
    k = max(1, len(ug) // 5)
    val_g = set(ug[:k])
    val = np.array([g in val_g for g in groups])
    tr = ~val

    x_mu, x_sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    ys = [yb, yv, yp]
    y_mu = [y[tr].mean() for y in ys]
    y_sd = [y[tr].std() + 1e-6 for y in ys]

    net = Net(X.shape[1]).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    Xt = torch.as_tensor((X - x_mu) / x_sd, device=DEV)
    Yt = [torch.as_tensor((y - m) / s, device=DEV) for y, m, s in zip(ys, y_mu, y_sd)]
    trm = torch.as_tensor(tr, device=DEV)
    vam = torch.as_tensor(val, device=DEV)

    for ep in range(a.epochs):
        opt.zero_grad()
        pb, pv, pp = net(Xt[trm])
        loss = (nn.functional.mse_loss(pb, Yt[0][trm])
                + nn.functional.mse_loss(pv, Yt[1][trm])
                + nn.functional.mse_loss(pp, Yt[2][trm]))
        loss.backward()
        opt.step()
        sched.step()
        if ep % 100 == 0:
            with torch.no_grad():
                pb, pv, pp = net(Xt[vam])
            print(f"ep {ep} loss {loss.item():.4f}")

    with torch.no_grad():
        pb, pv, pp = net(Xt[vam])
    ev = {}
    for name, pred, y in zip(["bits", "vmaf", "p05"],
                             [pb, pv, pp], ys):
        pred = pred.cpu().numpy()
        # de-standardize for MAE in original units
        mu = {"bits": y_mu[0], "vmaf": y_mu[1], "p05": y_mu[2]}[name]
        sd = {"bits": y_sd[0], "vmaf": y_sd[1], "p05": y_sd[2]}[name]
        pred = pred * sd + mu
        yt = y[val]
        ev[name] = {"mae": round(float(np.abs(pred - yt).mean()), 4),
                    "rmse": round(float(np.sqrt(((pred - yt) ** 2).mean())), 4)}
        print(f"head {name}: val mae={ev[name]['mae']} rmse={ev[name]['rmse']}")

    heads = {name: MLPHead(net, i, x_mu, x_sd, y_mu[i], y_sd[i])
             for i, name in enumerate(["bits", "vmaf", "p05"])}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    joblib.dump({"cols": fvec.COLS, "models": heads, "eval": ev, "backend": "mlp"},
                a.out)
    json.dump(ev, open(a.out.replace(".joblib", "_eval.json"), "w"), indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
