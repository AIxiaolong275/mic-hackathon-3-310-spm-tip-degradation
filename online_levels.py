# -*- coding: utf-8 -*-
"""Streaming level-derived features matching featlib_levels.build_level_features exactly for y >= 100."""
import numpy as np

from featlib_levels import build_level_features


def _names():
    _, names = build_level_features(np.zeros((1024, 12)), np.ones(1024))
    return names


NAMES = _names()


def _rollmean(arr, w, minp):
    seg = np.asarray(arr[max(0, len(arr) - w):], float)
    seg = seg[np.isfinite(seg)]
    return float(seg.mean()) if len(seg) >= minp else np.nan


class OnlineLevelFeatures:
    def __init__(self):
        self.rows = []
        self.rmax = []
        self.cnt = []
        self.rsum = []

    def update(self, levels, sigma):
        thr = max(5.0 * float(sigma), 0.25)
        lv = np.asarray(levels, float)
        r = np.where(np.isfinite(lv), lv / thr, np.nan)
        self.rows.append(r)
        fin = np.isfinite(r)
        c = int(fin.sum())
        self.cnt.append(float(c) if c > 0 else np.nan)
        self.rmax.append(float(r[fin].max()) if c > 0 else np.nan)
        self.rsum.append(float(r[fin].sum()) if c > 0 else np.nan)
        y = len(self.rows) - 1
        out = {}
        B = np.asarray(self.rows[: min(100, y + 1)], float)
        for w in (32, 96):
            minp = max(3, w // 8)
            seg = np.asarray(self.rows[max(0, y + 1 - w): y + 1], float)
            for i in range(12):
                a = seg[:, i]; a = a[np.isfinite(a)]
                out[f"rlv_{w}_{i}"] = float(a.mean()) if len(a) >= minp else np.nan
        for i in range(12):
            b = B[:, i]; b = b[np.isfinite(b)]
            bm = float(b.mean()) if len(b) >= 3 else np.nan
            out[f"drlv32_{i}"] = out[f"rlv_32_{i}"] - bm
            out[f"drlv96_{i}"] = out[f"rlv_96_{i}"] - bm
        out["rung_cnt_32"] = _rollmean(self.cnt, 32, 4)
        out["rung_max_32"] = _rollmean(self.rmax, 32, 4)
        Bm = np.asarray(self.rmax[: min(100, y + 1)], float); Bm = Bm[np.isfinite(Bm)]
        out["drung_max_32"] = out["rung_max_32"] - (float(Bm.mean()) if len(Bm) >= 3 else np.nan)
        out["rung_sum_32"] = _rollmean(self.rsum, 32, 4)
        Bs = np.asarray(self.rsum[: min(100, y + 1)], float); Bs = Bs[np.isfinite(Bs)]
        out["drung_sum_32"] = out["rung_sum_32"] - (float(Bs.mean()) if len(Bs) >= 3 else np.nan)
        return np.array([out[k] for k in NAMES], dtype=np.float32).reshape(1, -1)
