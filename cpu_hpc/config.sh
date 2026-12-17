# Paths used by every script. WORK = the cloned repo folder (the parent of cpu_hpc),
# wherever it is, so no path needs editing.
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VENV="$WORK/venv"                          # Python virtual environment
CODE="$WORK/cpu_hpc"                       # this folder
DA3_SRC="$WORK/depth-anything-3/src"       # Depth Anything 3 source (copied from your repo)
DA3_W="$WORK/weights/da3-base"             # DA3-BASE weights (downloaded on the login node)
YOLO_W="$WORK/weights/yolo26s-seg.pt"      # YOLO26-seg weights (copied from your repo)
DATA="$WORK/data"                          # videos / image folders
CACHE="$WORK/cache"                        # saved seg + depth (output of the array job)
EVAL="$WORK/eval"                          # tables and CSVs (output of the eval job)

export HF_HOME="$WORK/hf_home" YOLO_CONFIG_DIR="$WORK/yolo_cfg"
