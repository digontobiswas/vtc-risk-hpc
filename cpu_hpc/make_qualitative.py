"""Qualitative figure (Fig. 3): RGB | masks | depth | risk with bands, one row per dataset.

The frame shown for each dataset is the one where depth changed the critical band and the
risk peak is highest (falls back to the highest-risk frame).
Usage (cpu_hpc folder, venv active):
  python3 make_qualitative.py --cache ../cache --eval ../eval --lam 2.0 \
      bdd100k=../data/bdd100k_00a0f008.mov highway=../data/highway_challenge.mp4 \
      kitti=../data/kitti_raw/2011_09_26/2011_09_26_drive_0009_sync/image_02/data \
      real=../data/real_whatsapp.mp4
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_cache import HIGH_RISK, LUT, REGION_WEIGHTS, band_urgency, load
from frames import iter_frames

TITLES = {"bdd100k": "BDD100K", "highway": "Highway clip", "kitti": "KITTI raw", "real": "Real-world"}


def pick_frame(eval_dir, name, lam, available):
    f = pd.read_csv(os.path.join(eval_dir, f"{name}_frames.csv"))
    f = f[(f.variant == "exp") & (f.norm == "clip_p95") & np.isclose(f.lam, lam) & f.frame.isin(available)]
    cand = f[f.dec_changed == 1]
    cand = cand if len(cand) else f
    return int(cand.sort_values("peak_risk").frame.iloc[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="name=path, same as make_chunks.py")
    ap.add_argument("--cache", default="../cache")
    ap.add_argument("--eval", default="../eval")
    ap.add_argument("--lam", type=float, default=2.0)
    a = ap.parse_args()

    rows = [s.split("=", 1) for s in a.sources]
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})
    fig, axs = plt.subplots(len(rows), 4, figsize=(7.16, 1.25 * len(rows) + 0.25), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for r, (name, src) in enumerate(rows):
        frame, seg, depth, _ = load(os.path.join(a.cache, name))
        p95 = float(np.percentile(depth[:: max(1, len(depth) // 200)].astype(np.float32), 95))
        fi = pick_frame(a.eval, name, a.lam, set(frame.tolist()))
        k = int(np.nonzero(frame == fi)[0][0])
        rgb = next(iter_frames(src, fi, fi + 1, seg.shape[2]))[1]
        s, d = seg[k], depth[k].astype(np.float32)
        R = LUT[s] * np.exp(-a.lam * d / p95)
        U = band_urgency(R)

        overlay = rgb.astype(np.float32) / 255
        for j, c in enumerate([c for c in np.unique(s) if c > 0]):
            m = s == c
            overlay[m] = 0.45 * overlay[m] + 0.55 * np.array(cmap(j % 10)[:3])
        panels = [(rgb, None), (overlay, None), (d, "magma_r"), (R, "inferno")]
        for col, (img, cm) in enumerate(panels):
            ax = axs[r, col]
            im = ax.imshow(img, cmap=cm, vmin=0 if col == 3 else None, vmax=1.3 if col == 3 else None)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 3:
                h = R.shape[0]
                edges = np.linspace(0, h, len(REGION_WEIGHTS) + 1)
                for e in edges[1:-1]:
                    ax.axhline(e, color="w", lw=0.5, ls="--")
                b = int(U.argmax())
                ax.axhspan(edges[b], edges[b + 1], fill=False, ec="#2ecc71", lw=1.2)
        axs[r, 0].set_ylabel(f"{TITLES.get(name, name)}\nframe {fi}", fontsize=6.5)
    for col, t in enumerate(["Input", "YOLO26-seg masks", "DA3 depth (far = dark)",
                             rf"Risk $R$ ($\lambda$={a.lam:g}), critical band"]):
        axs[0, col].set_title(t, fontsize=7, pad=2)
    fig.tight_layout(pad=0.2, w_pad=0.2, h_pad=0.3)
    os.makedirs(a.eval, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.eval, f"fig3_qualitative.{ext}"), dpi=250)
    print("wrote", os.path.join(a.eval, "fig3_qualitative.pdf"))


if __name__ == "__main__":
    main()
