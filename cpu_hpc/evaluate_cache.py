"""Compute every risk variant and metric from the cached segmentation + depth.

Usage:  python3 evaluate_cache.py --cache cache --out eval [--workers 16]
Writes  eval/<dataset>_frames.csv  (one row per frame x setting)
        eval/summary.csv           (mean over frames, per dataset x setting)

Settings
  norm     frame_max : D / max(D) per frame  (what the VTC2026 paper used)
           clip_p95  : D / P95(D) of the whole clip (fixed scale, comparable across frames)
  variant  exp | linear | inverse | semantic_only | depth_only
  lam      depth attenuation rate (ignored by inverse and semantic_only)

Per-frame metrics
  mean_risk      mean of R over the image
  peak_risk      max of R
  area_hr        fraction of pixels with R > TAU
  rho            share of total risk on HIGH_RISK classes
  decision       index of the band with the largest urgency U_i (0 = top, 3 = bottom)
  dec_changed    1 if the decision differs from the semantic-only decision (what depth adds)
  close_high     1 if a HIGH_RISK pixel has normalised depth < NEAR
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

# class id = COCO id + 1; every id not listed has weight 0
CLASS_WEIGHTS = {1: 1.30,   # person
                 2: 1.10,   # bicycle
                 3: 1.20,   # car
                 4: 1.10,   # motorcycle
                 6: 1.00,   # bus
                 8: 1.20,   # truck  (was missing in the VTC2026 run -> weight 0)
                 17: 0.50,  # dog
                 18: 0.50}  # cat
HIGH_RISK = (1, 2, 3, 4, 6, 8)
REGION_WEIGHTS = np.array([0.4, 0.6, 0.8, 1.0])   # top band ... bottom band (nearest)
TAU, NEAR = 0.6, 0.25
LAMBDAS = (0.05, 0.10, 0.15, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
NORMS = ("frame_max", "clip_p95")

LUT = np.zeros(256, np.float32)
for k, v in CLASS_WEIGHTS.items():
    LUT[k] = v


def settings():
    s = [("semantic_only", "none", np.nan)]
    for norm in NORMS:
        s.append(("inverse", norm, np.nan))
        for lam in LAMBDAS:
            s += [("exp", norm, lam), ("linear", norm, lam), ("depth_only", norm, lam)]
    return s


def risk(w, d, variant, lam):
    if variant == "semantic_only":
        return w
    if variant == "exp":
        return w * np.exp(-lam * d)
    if variant == "linear":
        return w * np.clip(1.0 - lam * d, 0.0, None)
    if variant == "inverse":
        return w / np.maximum(d, 1e-3)
    if variant == "depth_only":
        return np.exp(-lam * d)
    raise ValueError(variant)


def band_urgency(R):
    bands = np.array_split(R, len(REGION_WEIGHTS), axis=0)
    return REGION_WEIGHTS * np.array([b.mean() for b in bands])


_G = {}


def _init(seg, depth, p95):
    _G.update(seg=seg, depth=depth, p95=p95)


def _frame(k):
    seg = _G["seg"][k]
    d_raw = _G["depth"][k].astype(np.float32)
    w = LUT[seg]
    hi = np.isin(seg, HIGH_RISK)
    dn = {"frame_max": d_raw / (d_raw.max() + 1e-8), "clip_p95": d_raw / _G["p95"], "none": d_raw}
    sem_dec = int(band_urgency(w).argmax())
    rows = []
    for variant, norm, lam in settings():
        d = dn[norm]
        R = risk(w, d, variant, lam)
        tot = float(R.sum())
        dec = int(band_urgency(R).argmax())
        rows.append(dict(variant=variant, norm=norm, lam=lam,
                         mean_risk=float(R.mean()), peak_risk=float(R.max()),
                         area_hr=float((R > TAU).mean()),
                         rho=float(R[hi].sum() / tot) if tot > 0 else 0.0,
                         decision=dec, dec_changed=int(dec != sem_dec),
                         close_high=int(bool((hi & (d < NEAR)).any())) if norm != "none" else 0,
                         has_object=int(hi.any())))
    return k, rows


def load(name_dir):
    parts = sorted(glob.glob(os.path.join(name_dir, "part_*.npz")))
    if not parts:
        raise FileNotFoundError(name_dir)
    zs = [np.load(p) for p in parts]
    frame = np.concatenate([z["frame"] for z in zs])
    order = np.argsort(frame)
    seg = np.concatenate([z["seg"] for z in zs])[order]
    depth = np.concatenate([z["depth"] for z in zs])[order]
    t = np.concatenate([z["time_ms"] for z in zs])[order]
    frame = frame[order]
    gaps = np.setdiff1d(np.arange(frame.max() + 1), frame)
    if len(gaps):
        print(f"WARNING {os.path.basename(name_dir)}: {len(gaps)} frames missing, e.g. {gaps[:10]}")
    return frame, seg, depth, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summaries = []
    for name_dir in sorted(d for d in glob.glob(os.path.join(a.cache, "*")) if os.path.isdir(d)):
        name = os.path.basename(name_dir)
        frame, seg, depth, t = load(name_dir)
        sample = depth[:: max(1, len(depth) // 200)].astype(np.float32)
        p95 = float(np.percentile(sample, 95))
        print(f"{name}: {len(frame)} frames, clip P95 depth = {p95:.3f}", flush=True)
        with Pool(a.workers, initializer=_init, initargs=(seg, depth, p95)) as pool:
            res = pool.map(_frame, range(len(frame)), chunksize=8)
        rows = [dict(dataset=name, frame=int(frame[k]), **r) for k, rs in res for r in rs]
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(a.out, f"{name}_frames.csv"), index=False)
        g = df.groupby(["variant", "norm", "lam"], dropna=False)
        s = g[["mean_risk", "peak_risk", "area_hr", "rho", "dec_changed", "close_high"]].mean()
        s["frames"] = g.size()
        s = s.reset_index()
        s.insert(0, "dataset", name)
        s["clip_p95"] = p95
        s["cpu_seg_ms"], s["cpu_depth_ms"] = np.median(t[:, 0]), np.median(t[:, 1])
        summaries.append(s)
    out = pd.concat(summaries, ignore_index=True)
    out.to_csv(os.path.join(a.out, "summary.csv"), index=False, float_format="%.4f")
    print("wrote", os.path.join(a.out, "summary.csv"))


if __name__ == "__main__":
    main()
