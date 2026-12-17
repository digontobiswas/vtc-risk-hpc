#!/bin/bash
# One array task = one chunk of frames (a line of jobs/chunks.txt).
# Submit from the cpu_hpc folder:  sbatch --array=0-N%20 jobs/cache.slurm
#SBATCH -J risk-cache
#SBATCH -p shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/cache_%A_%a.out
#SBATCH -e logs/cache_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$VENV/bin/activate"
export PYTHONPATH="$DA3_SRC:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 YOLO_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" jobs/chunks.txt)
IFS=$'\t' read -r name src start end <<< "$line"
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $name frames $start-$end"

python3 cache_frames.py --name "$name" --source "$src" --start "$start" --end "$end" \
    --out "$CACHE" --yolo "$YOLO_W" --da3 "$DA3_W" --threads "$SLURM_CPUS_PER_TASK"
