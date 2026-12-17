#!/bin/bash
# Run after every cache task has finished:  sbatch jobs/eval.slurm
# (or chain it:  sbatch --dependency=afterok:<cache_job_id> jobs/eval.slurm)
#SBATCH -J risk-eval
#SBATCH -p shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/eval_%j.out
#SBATCH -e logs/eval_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$VENV/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1      # parallelism comes from the worker pool

python3 evaluate_cache.py --cache "$CACHE" --out "$EVAL" --workers "$SLURM_CPUS_PER_TASK"
python3 make_tables_v2.py --summary "$EVAL/summary.csv" --norm clip_p95 --lam 1.0
