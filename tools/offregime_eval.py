#!/usr/bin/env python3
"""Score an existing model's heads on a dataset (out-of-regime error check).

Prints per-head MAE/RMSE of `model.joblib` predictions vs measured labels in
the given rows — i.e. how the old HD-regime model performs on the new 4K-regime
corpus, to be compared against the new model's own CV numbers from train.py.

Usage: offregime_eval.py MODEL.joblib dataset4k/*.jsonl
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np

import fvec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("dataset", nargs="+")
    a = ap.parse_args()

    blob = joblib.load(a.model)
    rows = []
    for p in a.dataset:
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    X = np.array([fvec.gop_x(r["crf"], r["features"]) for r in rows],
                 dtype=np.float64)
    y = {
        "bits": np.array([math.log(r["labels"]["bits"] / r["frames"])
                          for r in rows]),
        "vmaf": np.array([r["labels"]["vmaf_mean"] for r in rows],
                         dtype=np.float64),
        "p05": np.array([r["labels"]["vmaf_p05"] for r in rows],
                        dtype=np.float64),
    }
    print(f"{a.model}: {len(rows)} rows scored")
    out = {}
    for name, yy in y.items():
        pred = blob["models"][name].predict(X)
        mae = float(np.mean(np.abs(pred - yy)))
        rmse = float(np.sqrt(np.mean((pred - yy) ** 2)))
        out[name] = {"mae": round(mae, 4), "rmse": round(rmse, 4)}
        print(f"head {name}: mae={out[name]['mae']} rmse={out[name]['rmse']}")
    suffix = "_offregime.json"
    json.dump(out, open(a.model.replace(".joblib", suffix), "w"), indent=1)
    print("saved", a.model.replace(".joblib", suffix))


if __name__ == "__main__":
    main()
