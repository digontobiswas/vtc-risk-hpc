#!/bin/bash
# KITTI LiDAR-oracle comparison (CPU only, no neural network). Submit from cpu_hpc:
#   sbatch jobs/lidar.slurm
#SBATCH -J risk-lidar
#SBATCH -p shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/lidar_%j.out
#SBATCH -e logs/lidar_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$VENV/bin/activate"

python3 lidar_compare.py --cache "$CACHE/kitti" \
    --kitti "$DATA/kitti_raw/2011_09_26" --drive 2011_09_26_drive_0009_sync --out "$EVAL"
