# -*- coding: utf-8 -*-
"""Generate synthetic 3.10 scans with the official simulator and extract per-line features.

Each scan is fully determined by its seeds/meta (stored in meta.jsonl), so raw
height maps can be regenerated on demand by `regen_scan(meta)`.

Usage:
  python synth_gen.py --n 1200 --workers 7 --out D:/Microscopy Hackathon 3/work/afm_3.10/synth/feat
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = "D:/Microscopy Hackathon 3/work/afm_3.10/data/extracted"
sys.path.insert(0, ROOT + "/code")
from simulator import surfaces, tips, twin  # noqa: E402
from evaluation import baseline as bl  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

CATS = tuple(surfaces.SURFACE_KINDS)  # beads linear_fibers circular_fibers pores bacteria grating
KINDS = tuple(tips.CLASSES)           # clean gradual_blunting abrupt_fracture double_tip debris_pickup
BASE_SEED = 20261215
N_LINES = 1024


def lr_rich(row_trace, row_retrace, pixel_size_nm, config=bl.CONFIG):
    """Official apparent_log_radius plus the residual level at each radius rung.

    The lr value is computed exactly as evaluation.baseline.apparent_log_radius;
    levels holds max(0, residual level) for every rung evaluated before the early
    exit (nan for rungs not reached)."""
    z, sigma = bl.combine_channels(row_trace, row_retrace)
    factor = max(1, int(round(pixel_size_nm / config["work_step_nm"])))
    if factor > 1:
        z = bl.upsample(z, factor)
    step = pixel_size_nm / factor
    threshold = max(config["noise_sigmas"] * sigma, config["residual_floor_nm"])
    kth = config["count"] * factor
    previous = 0.0
    levels = np.full(len(bl.RADII_NM), np.nan)
    for i, radius in enumerate(bl.RADII_NM):
        residual = z - bl.opening_1d(z, bl.cap_profile(radius, step, config["cap_fraction"]))
        level = np.partition(residual, -kth)[-kth]
        levels[i] = level
        if level > threshold:
            if i == 0:
                lr = float(bl._LOG_RADII[0])
            else:
                part = (threshold - previous) / (level - previous)
                lr = float(bl._LOG_RADII[i - 1] + part * (bl._LOG_RADII[i] - bl._LOG_RADII[i - 1]))
            return lr, levels, sigma, threshold
        previous = max(level, 0.0)
    return float("nan"), levels, sigma, threshold


def draw_meta(i, base_seed=BASE_SEED):
    """Deterministic draw of one synthetic scan's parameters (class balanced)."""
    rng = np.random.Generator(np.random.PCG64([base_seed, int(i)]))
    cls = int(i % 5)
    kind = KINDS[cls]
    cat = CATS[int(rng.integers(len(CATS)))]
    pitch = float([1.0, 5.0][int(rng.integers(2))])
    seed = int(rng.integers(0, 2 ** 62))
    tip_seed = int(rng.integers(0, 2 ** 62))
    surf_seed = int(rng.integers(0, 2 ** 62))
    conf_seed = int(rng.integers(0, 2 ** 62))
    return dict(idx=int(i), cls=cls, kind=kind, cat=cat, pitch=pitch, seed=seed,
                tip_seed=tip_seed, surf_seed=surf_seed, conf_seed=conf_seed)


def regen_scan(meta):
    """Rebuild (surface, schedule, scan, schedule_meta) exactly from stored meta."""
    pitch = float(meta["pitch"])
    S = surfaces.generate_surface(meta["cat"], seed=int(meta["surf_seed"]), pixel_size_nm=pitch)
    schedule, smeta = tips.sample_tip_schedule(meta["kind"], seed=int(meta["tip_seed"]),
                                               pixel_size_nm=pitch, n_lines=N_LINES)
    conf = twin.sample_confounders(int(meta["conf_seed"]))
    rate = twin.sample_line_rate_hz(int(meta["seed"]), pitch)
    scan = twin.simulate_scan(S, schedule, pitch, seed=int(meta["seed"]), confounders=conf,
                              line_rate_hz=rate)
    return S, schedule, scan, smeta


def true_radius_per_line(schedule):
    R = np.empty(len(schedule), np.float64)
    for y, st in enumerate(schedule):
        R[y] = max(float(st.radius_nm), float(st.plateau_radius_nm))
    return R


def work(job):
    meta, out_dir = job
    out = Path(out_dir) / f"syn_{meta['idx']:05d}.npz"
    try:
        S, schedule, scan, smeta = regen_scan(meta)
        tr = scan["height_trace"]; rt = scan["height_retrace"]
        px = float(meta["pitch"])
        n = N_LINES
        lr = np.full(n, np.nan, np.float32)
        levels = np.full((n, len(bl.RADII_NM)), np.nan, np.float32)
        sigma = np.empty(n, np.float32); sharp = np.empty(n, np.float32)
        trdiff = np.empty(n, np.float32); zstd = np.empty(n, np.float32)
        for y in range(n):
            l, lv, sig, thr = lr_rich(tr[y], rt[y], px)
            lr[y] = l; levels[y] = lv; sigma[y] = sig
            z, _ = bl.combine_channels(tr[y], rt[y])
            hp = z - gaussian_filter1d(z, 3.0)
            sharp[y] = np.sqrt(np.mean(hp * hp))
            # trace-retrace difference spread (same definition as cache_features.combine)
            d = tr[y].astype(np.float64) - rt[y].astype(np.float64)
            off = np.median(d)
            trdiff[y] = 1.4826 * np.median(np.abs(d - off)) / np.sqrt(2.0)
            zstd[y] = np.std(z)
        R_true = true_radius_per_line(schedule)
        onset = int(smeta["onset_line"])
        np.savez(out, lr=lr, levels=levels, sigma=sigma, sharp=sharp, trdiff=trdiff,
                 zstd=zstd, R_true=R_true.astype(np.float32),
                 cls=np.int64(meta["cls"]), onset=np.int64(onset),
                 first_observable_line=np.int64(meta.get("first_observable_line", -1)))
        meta2 = {**meta, "onset": onset, "tip_params": smeta["tip_params"],
                 "first_observable_line": int(meta.get("first_observable_line", -1))}
        return meta["idx"], "ok", meta2
    except Exception as e:  # noqa: BLE001
        return meta["idx"], "ERR " + repr(e), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", default="D:/Microscopy Hackathon 3/work/afm_3.10/synth/feat")
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta_path = out.parent / "meta.jsonl"
    done = set()
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            try: done.add(json.loads(line)["idx"])
            except Exception: pass
    jobs = []
    for i in range(args.start, args.start + args.n):
        if i in done: continue
        if (out / f"syn_{i:05d}.npz").exists() and i in done: continue
        jobs.append((draw_meta(i), str(out)))
    print(f"jobs {len(jobs)} (already done {len(done)})", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(meta_path, "a", encoding="utf-8") as mf:
        for k, (idx, status, m) in enumerate(ex.map(work, jobs, chunksize=4), 1):
            if status == "ok":
                mf.write(json.dumps(m, ensure_ascii=False) + "\n"); mf.flush()
            else:
                print("ERR", idx, status, flush=True)
            if k % 25 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} elapsed {el:.0f}s eta {el/k*(len(jobs)-k):.0f}s", flush=True)
    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
