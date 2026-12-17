"""Compare the camera-only risk map with a LiDAR "oracle" on KITTI raw.

Only the depth source changes: the cached YOLO26 masks and class weights are shared.
  DA3 risk     R = w * exp(-lam * D_da3 / P95_da3)              (the paper's map, per pixel)
  LiDAR risk   R = w * exp(-lam * D_lidar / (s * P95_da3))       (per object, median LiDAR depth)
s = median(D_lidar / D_da3) over all LiDAR pixels of the clip, so both use the same
reference distance and lam means the same thing for both.

Objects = connected components of each weighted class. Only objects hit by >= MIN_PTS
LiDAR points are used (in all maps), so every comparison is made on the same objects.

Per lam it reports, over frames with at least one such object:
  band_agree_da3   critical band from DA3 risk  == critical band from LiDAR risk
  band_agree_sem   critical band from semantics == critical band from LiDAR risk
  top_agree_da3    highest-risk object (DA3)     == highest-risk object (LiDAR)
  top_agree_sem    highest-weight object (ties: largest)  == LiDAR top object
  top_agree_bottom lowest object in the image (bottom-most pixel) == LiDAR top object
  risk_corr        Pearson r of object risk, DA3 vs LiDAR
and once: AbsRel / delta<1.25 of scaled DA3 depth vs LiDAR on object pixels, and nearest-object
hit rate (object nearest by DA3 == object nearest by LiDAR).

Usage:  python3 lidar_compare.py --cache ../cache/kitti \
            --kitti ../data/kitti_raw/2011_09_26 --drive 2011_09_26_drive_0009_sync --out ../eval
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import ndimage

from evaluate_cache import LUT, REGION_WEIGHTS, band_urgency, load

LAMBDAS = (0.5, 1.0, 2.0, 3.0, 5.0)
MIN_PTS = 3


def read_calib(path):
    out = {}
    with open(path) as f:
        for line in f:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            try:
                out[k.strip()] = np.array([float(x) for x in v.split()])
            except ValueError:
                pass
    return out


def projector(kitti_date_dir):
    c2c = read_calib(os.path.join(kitti_date_dir, "calib_cam_to_cam.txt"))
    v2c = read_calib(os.path.join(kitti_date_dir, "calib_velo_to_cam.txt"))
    R, T = v2c["R"].reshape(3, 3), v2c["T"].reshape(3, 1)
    R_rect = c2c["R_rect_00"].reshape(3, 3)
    P = c2c["P_rect_02"].reshape(3, 4)
    W, H = (int(x) for x in c2c["S_rect_02"])

    def project(velo_xyz, out_w, out_h):
        """velodyne points (N,3) -> sparse depth image (out_h, out_w), 0 = no return."""
        X = velo_xyz[velo_xyz[:, 0] > 0.5].T                 # in front of the car
        cam = R_rect @ (R @ X + T)
        img = P @ np.vstack([cam, np.ones((1, cam.shape[1]))])
        z = cam[2]
        ok = z > 0.5
        u, v, z = img[0, ok] / img[2, ok], img[1, ok] / img[2, ok], z[ok]
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u = (u[ok] * out_w / W).astype(int)
        v = (v[ok] * out_h / H).astype(int)
        z = z[ok]
        depth = np.full((out_h, out_w), np.inf, np.float32)
        np.minimum.at(depth, (v, u), z.astype(np.float32))   # nearest return per pixel
        depth[np.isinf(depth)] = 0
        return depth

    return project


def objects(seg):
    """Connected components of every weighted class -> list of (mask, class_id)."""
    out = []
    for c in np.unique(seg):
        if LUT[c] <= 0:
            continue
        lab, n = ndimage.label(seg == c)
        out += [(lab == k, int(c)) for k in range(1, n + 1)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="cache folder of the KITTI clip")
    ap.add_argument("--kitti", required=True, help="KITTI date folder, e.g. .../2011_09_26")
    ap.add_argument("--drive", required=True, help="e.g. 2011_09_26_drive_0009_sync")
    ap.add_argument("--out", default="eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    frame, seg, depth, _ = load(a.cache)
    h, w = seg.shape[1:]
    img_dir = os.path.join(a.kitti, a.drive, "image_02", "data")
    velo_dir = os.path.join(a.kitti, a.drive, "velodyne_points", "data")
    stems = [os.path.splitext(f)[0] for f in sorted(os.listdir(img_dir)) if f.endswith(".png")]
    project = projector(a.kitti)
    p95 = float(np.percentile(depth[:: max(1, len(depth) // 200)].astype(np.float32), 95))

    # pass 1: LiDAR depth per frame (matched by file name, not by order) and the global scale s
    lidar, ratios = {}, []
    for k, i in enumerate(frame):
        vf = os.path.join(velo_dir, stems[i] + ".bin")
        if not os.path.exists(vf):
            continue
        L = project(np.fromfile(vf, np.float32).reshape(-1, 4)[:, :3], w, h)
        lidar[k] = L
        d = depth[k].astype(np.float32)
        m = (L > 0) & (d > 0)
        ratios.append(np.median(L[m] / d[m]))
    s = float(np.median(ratios))
    print(f"{len(lidar)}/{len(frame)} frames have a LiDAR scan; scale s = {s:.3f} m per DA3 unit "
          f"(per-frame IQR {np.percentile(ratios, 25):.3f}-{np.percentile(ratios, 75):.3f})")

    rows, depth_err, near_hit = [], [], []
    for k, L in lidar.items():
        d = depth[k].astype(np.float32)
        objs = []
        for mask, c in objects(seg[k]):
            hits = mask & (L > 0)
            if hits.sum() < MIN_PTS:
                continue
            zl = float(np.median(L[hits]))
            zd = float(np.median(d[mask]))
            objs.append(dict(mask=mask, w=float(LUT[c]), zl=zl, zd=zd, area=int(mask.sum()),
                             bottom=int(np.nonzero(mask)[0].max())))
            depth_err.append((s * d[hits] - L[hits]) / L[hits])
        if not objs:
            continue
        near_hit.append(int(np.argmin([o["zd"] for o in objs]) == np.argmin([o["zl"] for o in objs])))
        W_map = np.zeros((h, w), np.float32)
        for o in objs:
            W_map[o["mask"]] = o["w"]
        sem_band = int(band_urgency(W_map).argmax())
        sem_top = max(range(len(objs)), key=lambda j: (objs[j]["w"], objs[j]["area"]))
        bottom_top = int(np.argmax([o["bottom"] for o in objs]))
        for lam in LAMBDAS:
            R_da3 = W_map * np.exp(-lam * d / p95)
            R_lid = np.zeros((h, w), np.float32)
            r_da3, r_lid = [], []
            for o in objs:
                rl = o["w"] * np.exp(-lam * o["zl"] / (s * p95))
                R_lid[o["mask"]] = rl
                r_lid.append(rl)
                r_da3.append(o["w"] * np.exp(-lam * o["zd"] / p95))
            lid_band = int(band_urgency(R_lid).argmax())
            lid_top = int(np.argmax(r_lid))
            rows.append(dict(frame=int(frame[k]), lam=lam, n_obj=len(objs),
                             band_agree_da3=int(band_urgency(R_da3).argmax() == lid_band),
                             band_agree_sem=int(sem_band == lid_band),
                             top_agree_da3=int(np.argmax(r_da3) == lid_top),
                             top_agree_sem=int(sem_top == lid_top),
                             top_agree_bottom=int(bottom_top == lid_top),
                             r_da3=r_da3, r_lid=r_lid))

    df = pd.DataFrame(rows)
    summ = []
    for lam, g in df.groupby("lam"):
        x = np.concatenate([np.array(v) for v in g.r_da3])
        y = np.concatenate([np.array(v) for v in g.r_lid])
        summ.append(dict(lam=lam, frames=len(g), objects=int(g.n_obj.sum()),
                         band_agree_da3=g.band_agree_da3.mean(), band_agree_sem=g.band_agree_sem.mean(),
                         top_agree_da3=g.top_agree_da3.mean(), top_agree_sem=g.top_agree_sem.mean(),
                         top_agree_bottom=g.top_agree_bottom.mean(),
                         risk_corr=float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else np.nan))
    summ = pd.DataFrame(summ)
    e = np.abs(np.concatenate(depth_err))
    extra = dict(scale_s=s, absrel=float(np.mean(e)), absrel_median=float(np.median(e)),
                 delta_1_25=float(np.mean(e < 0.25)), nearest_hit=float(np.mean(near_hit)),
                 frames_with_lidar=len(lidar), frames_used=int(df.frame.nunique()))

    df.drop(columns=["r_da3", "r_lid"]).to_csv(os.path.join(a.out, "lidar_frames.csv"), index=False)
    summ.to_csv(os.path.join(a.out, "lidar_summary.csv"), index=False, float_format="%.4f")
    pd.Series(extra).to_csv(os.path.join(a.out, "lidar_depth.csv"), header=["value"], float_format="%.4f")

    tex = [r"\begin{table}[!t]\centering\small",
           r"\caption{Agreement with a LiDAR oracle on KITTI (" + f"{extra['frames_used']}" +
           r" frames). Band: same critical band; Top: same highest-risk object.}\label{tab:lidar}",
           r"\begin{tabular}{lccccc}\toprule",
           r"$\lambda$ & Band (ours) & Band (sem.) & Top (ours) & Top (sem.) & Top (bottom) \\\midrule"]
    for _, r in summ.iterrows():
        tex.append(f"{r.lam:g} & {r.band_agree_da3:.3f} & {r.band_agree_sem:.3f} & {r.top_agree_da3:.3f} "
                   f"& {r.top_agree_sem:.3f} & {r.top_agree_bottom:.3f} \\\\")
    tex += [r"\bottomrule\end{tabular}", r"\end{table}"]
    with open(os.path.join(a.out, "tables_lidar.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")

    print(summ.to_string(index=False))
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in extra.items()})
    print("wrote", os.path.join(a.out, "lidar_summary.csv"), "and tables_lidar.tex")


if __name__ == "__main__":
    main()
