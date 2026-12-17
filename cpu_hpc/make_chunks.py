"""Split every source into frame chunks; one chunk = one Slurm array task.

Usage:  python3 make_chunks.py --chunk 100 bdd100k=data/bdd.mov highway=data/clip.mp4 ...
Writes jobs/chunks.txt (name source start end) and prints the --array range to use.
"""
import argparse
import os

from frames import count_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="name=path (video file or image folder)")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "jobs", "chunks.txt"))
    a = ap.parse_args()
    lines = []
    for item in a.sources:
        name, path = item.split("=", 1)
        path = os.path.abspath(path)
        n = count_frames(path)
        print(f"{name}: {n} frames  ({path})")
        for s in range(0, n, a.chunk):
            lines.append(f"{name}\t{path}\t{s}\t{min(s + a.chunk, n)}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} chunks -> {a.out}")
    print(f"submit with:  sbatch --array=0-{len(lines) - 1} jobs/cache.slurm")


if __name__ == "__main__":
    main()
