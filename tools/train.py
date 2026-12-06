#!/usr/bin/env python3
"""Train multi-head GOP R-D/VMAF model (PRD §17) from dataset/*.jsonl.

Heads: log bits/frame, vmaf_mean, vmaf_p05. Inputs: GOP content features + CRF.
CV split is by GOP group (all CRFs of one GOP stay in one fold) so curves of
unseen content are evaluated honestly. MVP backend: sklearn HGB; MLP on GPU is
a drop-in later.

Usage: train.py dataset/*.jsonl [--out models/model.joblib]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import fvec
COLS = fvec.COLS


def row_x(r):
    return fvec.gop_x(r["crf"], r["features"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="+")
    ap.add_argument("--out", default="/dd2/andrei/pertitle/models/model.joblib")
    ap.add_argument("--n-splits", type=int, default=5)
    a = ap.parse_args()

    rows = []
    for p in a.dataset:
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"{len(rows)} rows from {len(a.dataset)} files")

    X = np.array([row_x(r) for r in rows], dtype=np.float64)
    yb = np.array([math.log(r["labels"]["bits"] / r["frames"]) for r in rows])
    yv = np.array([r["labels"]["vmaf_mean"] for r in rows], dtype=np.float64)
    yp = np.array([r["labels"]["vmaf_p05"] for r in rows], dtype=np.float64)
    groups = np.array([f"{r['clip']}#{r['gop']}" for r in rows])

    n_g = len(set(groups))
    n_splits = max(2, min(a.n_splits, n_g))
    gkf = GroupKFold(n_splits=n_splits)

    def mae(a_, b_):
        return float(np.mean(np.abs(a_ - b_)))

    def rmse(a_, b_):
        return float(np.sqrt(np.mean((a_ - b_) ** 2)))

    heads = {"bits": yb, "vmaf": yv, "p05": yp}
    models, ev = {}, {}
    for name, y in heads.items():
        pred = np.zeros_like(y)
        for tr, te in gkf.split(X, y, groups):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        ev[name] = {"mae": round(mae(pred, y), 4), "rmse": round(rmse(pred, y), 4)}
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1)
        m.fit(X, y)
        models[name] = m
        print(f"head {name}: CV mae={ev[name]['mae']} rmse={ev[name]['rmse']}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    joblib.dump({"cols": COLS, "models": models, "eval": ev}, a.out)
    json.dump(ev, open(a.out.replace(".joblib", "_eval.json"), "w"), indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
