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


CLASS_COLORS = {1: "#d62728", 2: "#2ca02c", 3: "#1f77b4", 4: "#2ca02c", 6: "#9467bd", 8: "#ff7f0e",
                17: "#7f7f7f", 18: "#7f7f7f"}          # person, bicycle, car, motorcycle, bus, truck, dog, cat
BORDER = 0.04                                        # peak within 4% of the left/right/bottom edge = ego-vehicle part


def peak_on_border(R):
    h, w = R.shape
    y, x = np.unravel_index(int(R.argmax()), R.shape)
    m = BORDER
    return x < m * w or x > (1 - m) * w or y > (1 - m) * h


def pick_frame(eval_dir, name, lam, frame, seg, depth, p95):
    """Frame where depth changed the critical band and the risk peak is NOT on the image border,
    preferring the highest peak; falls back to any frame with a clean peak."""
    f = pd.read_csv(os.path.join(eval_dir, f"{name}_frames.csv"))
    f = f[(f.variant == "exp") & (f.norm == "clip_p95") & np.isclose(f.lam, lam) & f.frame.isin(set(frame.tolist()))]
    index = {int(v): i for i, v in enumerate(frame)}
    for cand in (f[f.dec_changed == 1], f[f.has_object == 1]):
        for fi in cand.sort_values("peak_risk", ascending=False).frame:
            k = index[int(fi)]
            R = LUT[seg[k]] * np.exp(-lam * depth[k].astype(np.float32) / p95)
            if R.max() > 0 and not peak_on_border(R):
                return int(fi)
    return int(f.sort_values("peak_risk").frame.iloc[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="name=path, same as make_chunks.py")
    ap.add_argument("--cache", default="../cache")
    ap.add_argument("--eval", default="../eval")
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--frames", nargs="*", default=[], help="optional overrides, e.g. bdd100k=625")
    a = ap.parse_args()
    override = {k: int(v) for k, v in (x.split("=") for x in a.frames)}

    rows = [s.split("=", 1) for s in a.sources]
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})
    data = []
    for name, src in rows:
        frame, seg, depth, _ = load(os.path.join(a.cache, name))
        p95 = float(np.percentile(depth[:: max(1, len(depth) // 200)].astype(np.float32), 95))
        fi = override.get(name) or pick_frame(a.eval, name, a.lam, frame, seg, depth, p95)
        data.append((name, src, frame, seg, depth, p95, fi))
    ratios = [d[3].shape[1] / d[3].shape[2] for d in data]
    panel_w = 7.16 / 4.15
    fig = plt.figure(figsize=(7.16, sum(panel_w * r for r in ratios) + 0.55))
    gs = fig.add_gridspec(len(data), 5, height_ratios=ratios, width_ratios=[1, 1, 1, 1, 0.04],
                          hspace=0.06, wspace=0.03, left=0.05, right=0.95, top=0.95, bottom=0.08)
    axs = np.array([[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(len(data))])
    for r, (name, src, frame, seg, depth, p95, fi) in enumerate(data):
        k = int(np.nonzero(frame == fi)[0][0])
        rgb = next(iter_frames(src, fi, fi + 1, seg.shape[2]))[1]
        s, d = seg[k], depth[k].astype(np.float32)
        R = LUT[s] * np.exp(-a.lam * d / p95)
        U = band_urgency(R)

        overlay = rgb.astype(np.float32) / 255
        for c in [c for c in np.unique(s) if c > 0]:
            col = np.array(matplotlib.colors.to_rgb(CLASS_COLORS.get(int(c), "#bcbd22")))
            m = s == c
            overlay[m] = 0.45 * overlay[m] + 0.55 * col
        panels = [(rgb, None), (overlay, None), (d, "magma_r"), (R, "inferno")]
        for col, (img, cm) in enumerate(panels):
            ax = axs[r, col]
            im = ax.imshow(img, cmap=cm, vmin=0 if col == 3 else None, vmax=1.3 if col == 3 else None,
                           aspect="auto")
            if col == 3:
                risk_im = im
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
    cax = fig.add_subplot(gs[:, 4])
    fig.colorbar(risk_im, cax=cax).set_label("risk $R$", labelpad=2)
    cax.tick_params(length=2, pad=1)
    import matplotlib.patches as mpatches
    legend = [mpatches.Patch(color=CLASS_COLORS[c], label=n) for c, n in
              [(1, "person"), (3, "car"), (8, "truck"), (6, "bus"), (2, "bicycle/motorcycle")]]
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, 0.0))
    os.makedirs(a.eval, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.eval, f"fig3_qualitative.{ext}"), dpi=250, bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.join(a.eval, "fig3_qualitative.pdf"))


if __name__ == "__main__":
    main()
