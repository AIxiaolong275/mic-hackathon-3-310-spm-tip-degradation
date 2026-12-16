# -*- coding: utf-8 -*-
"""Streaming per-line feature extractor matching featlib_synth.build_features exactly
for lines y >= 100 (baseline = first 100 lines)."""
import numpy as np
import pandas as pd

from featlib_synth import build_features, EPS


def _feature_names():
    n = 1024
    z = np.ones(n)
    _, names = build_features(np.ones(n), z, z, z, 1.0)
    return names


NAMES = _feature_names()
_IDX = {k: i for i, k in enumerate(NAMES)}
N_FEATURES = len(NAMES)


def _q(a, q):
    a = a[np.isfinite(a)]
    return float(np.quantile(a, q))


class OnlineFeatures:
    """Feed one line per step; get the feature vector for the current line."""

    def __init__(self, pitch):
        self.pitch = float(pitch)
        self.lr = []
        self.sharp = []
        self.trdiff = []
        self.zstd = []

    @staticmethod
    def _roll_lr(arr, w, kind):
        """pandas-rolling-compatible stat over the trailing w values."""
        n = len(arr)
        a = np.asarray(arr[max(0, n - w):n], dtype=float)
        minp = max(3, w // 8)
        fin = np.isfinite(a)
        cnt = int(fin.sum())
        if kind == "mean":
            return float(a[fin].mean()) if cnt >= minp else np.nan
        if kind == "max":
            return float(a[fin].max()) if cnt >= minp else np.nan
        if cnt < minp:
            return np.nan
        q = {"q25": 0.25, "q50": 0.50, "q75": 0.75, "q90": 0.90, "median": 0.5}[kind]
        return float(np.quantile(a[fin], q))

    def update(self, lr, sharp, trdiff, zstd):
        self.lr.append(float(lr))
        self.sharp.append(float(np.log(max(float(sharp), EPS))))
        self.trdiff.append(float(np.log(max(float(trdiff), EPS))))
        self.zstd.append(float(np.log(max(float(zstd), EPS))))
        y = len(self.lr) - 1
        lr_arr = self.lr
        out = {}

        # ---- baseline from first 100 lines
        B = lr_arr[: min(100, y + 1)]
        Bn = np.asarray(B, dtype=float)
        fin = np.isfinite(Bn)
        if fin.sum() >= 5:
            b_med = float(np.median(Bn[fin]))
            b_q25 = float(np.quantile(Bn[fin], 0.25))
            b_q75 = float(np.quantile(Bn[fin], 0.75))
            b_q90 = float(np.quantile(Bn[fin], 0.90))
            b_mad = float(np.median(np.abs(Bn[fin] - b_med))) + 0.05
            b_fin = float(fin.mean())
        else:
            b_med = b_q25 = b_q75 = b_q90 = np.nan
            b_mad = 0.2
            b_fin = float(fin.mean()) if len(fin) else 0.0
        out["b_med"] = b_med; out["b_q25"] = b_q25; out["b_mad"] = b_mad
        out["b_fin"] = b_fin; out["pitch"] = self.pitch

        # ---- lr rolling stats and deltas
        qcache = {}
        for w in (8, 24, 48, 96, 192):
            for how, b in (("q25", b_q25), ("q50", b_med), ("q75", b_q75), ("q90", b_q90)):
                v = self._roll_lr(lr_arr, w, how); qcache[(w, how)] = v
                out[f"lr_{how}_{w}"] = v
                if how == "q25": out[f"d_q25_{w}"] = v - b_q25
                elif how == "q50": out[f"d_q50_{w}"] = v - b_med
                elif how == "q75": out[f"d_q75_{w}"] = v - b_q75
                else: out[f"d_q90_{w}"] = v - b_q90
            a = np.asarray(lr_arr[max(0, y + 1 - w): y + 1], float)
            out[f"fin_{w}"] = float(np.isfinite(a).mean())
            mx = self._roll_lr(lr_arr, w, "max")
            out[f"lr_max_{w}"] = mx
            out[f"d_max_{w}"] = mx - b_q90
        for w in (8, 24, 48, 96, 192):
            out[f"z_q25_{w}"] = out[f"d_q25_{w}"] / b_mad
            out[f"z_q50_{w}"] = out[f"d_q50_{w}"] / b_mad

        # ---- trend (mean/q25 of window w vs value w lines ago)
        for w in (16, 48, 96):
            m1 = self._roll_lr(lr_arr, w, "mean")
            out[f"trend_{w}"] = m1 - (self._roll_lr(lr_arr[: y + 1 - w], w, "mean") if y >= w else np.nan)
            q1 = self._roll_lr(lr_arr, w, "q25")
            out[f"trend_q25_{w}"] = q1 - (self._roll_lr(lr_arr[: y + 1 - w], w, "q25") if y >= w else np.nan)

        # ---- lagged reference rise
        for w in (32, 64, 96):
            hist_now = self._roll_lr(lr_arr, w, "q90")
            lag = self._roll_lr(lr_arr[: y + 1 - w], w, "q90") if y >= w else np.nan
            out[f"rise_{w}"] = self._roll_lr(lr_arr, w, "q25") - lag
            out[f"rise_med_{w}"] = self._roll_lr(lr_arr, w, "q50") - lag

        # ---- expanding median
        fa = np.asarray(lr_arr, float); fa = fa[np.isfinite(fa)]
        exp_med = float(np.median(fa)) if len(fa) >= 20 else np.nan
        out["exp_med"] = exp_med
        out["d_exp_med"] = self._roll_lr(lr_arr, 48, "q25") - exp_med

        # ---- sharp / trdiff / zstd
        for nm, arr in (("sharp", self.sharp), ("trdiff", self.trdiff), ("zstd", self.zstd)):
            Ba = np.asarray(arr[: min(100, y + 1)], float)
            bm = float(np.nanmedian(Ba)); bmad = float(np.nanmedian(np.abs(Ba - bm))) + 0.05
            out[f"{nm}_base"] = bm
            for w in (24, 96):
                a = np.asarray(arr[max(0, y + 1 - w): y + 1], float)
                minp = max(3, w // 8)
                m = float(np.nanmean(a)) if np.isfinite(a).sum() >= minp else np.nan
                out[f"{nm}_d_{w}"] = m - bm
                out[f"{nm}_z_{w}"] = (m - bm) / bmad
                if y >= w:
                    seg = np.asarray(arr[max(0, y - 2 * w + 1): y - w + 1], float)
                    prev = float(np.nanmean(seg)) if np.isfinite(seg).sum() >= minp else np.nan
                else:
                    prev = np.nan
                out[f"{nm}_trend_{w}"] = m - prev

        X = np.array([out[k] for k in NAMES], dtype=np.float32).reshape(1, -1)
        return X
