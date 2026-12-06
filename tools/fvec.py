#!/usr/bin/env python3
"""Shared feature vector for GOP-VMAF model (train.py, allocate.py).
Set FVEC_OLD=1 to use the original 5-column set (A/B comparison)."""
import math
import os

COLS = ["crf", "log_c", "ydif", "ydif_std", "ydif_p95", "range",
        "contrast", "yavg", "satavg", "ydif_ratio"]
COLS_OLD = ["crf", "log_c", "ydif", "range", "satavg"]
_OLD = os.environ.get("FVEC_OLD") == "1"
if _OLD:
    COLS = COLS_OLD


def gop_x(crf, feats):
    """feats: dict with keys from extract_features.py gops entries."""
    c = feats.get("complexity") or 0.0
    x = [crf,
         math.log1p(c),
         feats.get("ydif") or 0.0,
         feats.get("ydif_std") or 0.0,
         feats.get("ydif_p95") or 0.0,
         feats.get("range") or 0.0,
         feats.get("contrast") or 0.0,
         feats.get("yavg") or 0.0,
         feats.get("satavg") or 0.0,
         feats.get("ydif_ratio") or 0.0]
    return [x[i] for i in (0, 1, 2, 5, 8)] if _OLD else x
