"""LaTeX tables for the revised paper, from eval/summary.csv.

Usage:  python3 make_tables_v2.py --summary eval/summary.csv --norm clip_p95 --lam 1.0
  --norm/--lam choose the setting reported as "proposed" (pick them from the lambda table).
Writes eval/tables_v2.tex and prints the lambda sweep so you can choose.
"""
import argparse
import os

import numpy as np
import pandas as pd

NAMES = {"bdd100k": "BDD100K", "kitti": "KITTI", "highway": "Highway clip", "real": "Real-world"}
COLS = [("mean_risk", r"$\bar R$"), ("peak_risk", r"$R_{\max}$"), ("area_hr", r"$A_{hr}$"),
        ("rho", r"$\rho$"), ("dec_changed", r"$\Delta_{dec}$")]


def pick(s, variant, norm=None, lam=None):
    q = s[s.variant == variant]
    if norm is not None:
        q = q[q.norm == norm]
    if lam is not None:
        q = q[np.isclose(q.lam, lam)]
    return q.set_index("dataset")


def table(caption, label, blocks, datasets):
    hdr = ["Setting", "Dataset"] + [c[1] for c in COLS]
    out = [r"\begin{table}[!t]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
           r"\begin{tabular}{ll" + "c" * len(COLS) + r"}\toprule", " & ".join(hdr) + r" \\\midrule"]
    for b, (name, q) in enumerate(blocks):
        for i, d in enumerate(datasets):
            vals = [f"{q.loc[d, c]:.4f}" if d in q.index else "--" for c, _ in COLS]
            out.append(" & ".join([name if i == 0 else "", NAMES.get(d, d)] + vals) + r" \\")
        if b < len(blocks) - 1:
            out.append(r"\midrule")
    return "\n".join(out + [r"\bottomrule\end{tabular}\end{table}", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="eval/summary.csv")
    ap.add_argument("--norm", default="clip_p95")
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    s = pd.read_csv(a.summary)
    datasets = [d for d in NAMES if d in set(s.dataset)] + sorted(set(s.dataset) - set(NAMES))

    sweep = s[(s.variant == "exp")].sort_values(["norm", "dataset", "lam"])
    print(sweep[["norm", "dataset", "lam", "mean_risk", "peak_risk", "area_hr", "rho", "dec_changed"]]
          .to_string(index=False))

    lam_tag = f"$\\lambda={a.lam:g}$"
    tex = [
        table(f"Effect of the attenuation rate (exponential, {a.norm.replace('_', ' ')} depth)",
              "tab:lambda", [(f"$\\lambda={l:g}$", pick(s, "exp", a.norm, l))
                             for l in sorted(s[s.variant == "exp"].lam.unique())], datasets),
        table(f"Effect of the attenuation function ({lam_tag})", "tab:func",
              [("Exponential", pick(s, "exp", a.norm, a.lam)), ("Linear", pick(s, "linear", a.norm, a.lam)),
               ("Inverse", pick(s, "inverse", a.norm))], datasets),
        table(f"Contribution of the cues ({lam_tag}); $\\Delta_{{dec}}$: share of frames whose critical "
              "band differs from the semantic-only decision", "tab:cue",
              [("Depth only", pick(s, "depth_only", a.norm, a.lam)), ("Semantic only", pick(s, "semantic_only")),
               ("Semantic + depth", pick(s, "exp", a.norm, a.lam))], datasets),
        table(f"Depth normalisation ({lam_tag}, exponential)", "tab:norm",
              [("Per-frame max", pick(s, "exp", "frame_max", a.lam)),
               ("Clip P95", pick(s, "exp", "clip_p95", a.lam))], datasets),
    ]
    out = os.path.join(os.path.dirname(a.summary) or ".", "tables_v2.tex")
    with open(out, "w") as f:
        f.write("\n".join(tex))
    print("wrote", out)


if __name__ == "__main__":
    main()
