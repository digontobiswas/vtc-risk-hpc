"""Run YOLO26-seg + Depth Anything 3 once on a chunk of frames and save the outputs.

Everything in the paper's tables is computed later from these files (evaluate_cache.py),
so the networks never have to run again when the risk formula, lambda or metrics change.

Usage (normally called by jobs/cache.slurm):
  python3 cache_frames.py --name bdd100k --source data/bdd.mov --start 0 --end 100 \
      --out cache --yolo weights/yolo26s-seg.pt --da3 weights/da3-base
"""
import argparse
import os
import time

import numpy as np
import torch

from frames import iter_frames
from models_cpu import MaskSegmenter, RawDepth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--out", default="cache")
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--da3", required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    out_dir = os.path.join(a.out, a.name)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"part_{a.start:06d}_{a.end:06d}.npz")
    if os.path.exists(out_file):
        print("already done:", out_file)
        return

    seg_model, depth_model = MaskSegmenter(a.yolo), RawDepth(a.da3)
    idx, segs, depths, times = [], [], [], []
    for i, rgb in iter_frames(a.source, a.start, a.end, a.width):
        t0 = time.perf_counter()
        seg = seg_model(rgb)
        t1 = time.perf_counter()
        depth = depth_model(rgb)
        t2 = time.perf_counter()
        idx.append(i); segs.append(seg); depths.append(depth.astype(np.float16))
        times.append((1e3 * (t1 - t0), 1e3 * (t2 - t1)))
        if len(idx) % 10 == 0:
            print(f"{a.name} frame {i}: seg {times[-1][0]:.0f} ms, depth {times[-1][1]:.0f} ms", flush=True)

    tmp = out_file + ".tmp.npz"                 # write then rename: no half-written parts
    np.savez_compressed(tmp, frame=np.array(idx, np.int32), seg=np.stack(segs),
                        depth=np.stack(depths), time_ms=np.array(times, np.float32))
    os.replace(tmp, out_file)
    print(f"saved {len(idx)} frames -> {out_file}")


if __name__ == "__main__":
    main()
