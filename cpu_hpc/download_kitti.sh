#!/bin/bash
# Download one KITTI raw sequence (synced + rectified images, LiDAR, calibration).
# Run on the LOGIN node (compute nodes have no internet):
#     bash download_kitti.sh                         # default: 2011_09_26_drive_0009 (city)
#     bash download_kitti.sh 2011_09_26_drive_0005   # any other raw sequence
# KITTI is licensed CC BY-NC-SA 3.0 (non-commercial research use); cite Geiger et al., IJRR 2013.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

DRIVE="${1:-2011_09_26_drive_0009}"
DATE="${DRIVE:0:10}"
BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
OUT="$DATA/kitti_raw"
mkdir -p "$OUT" && cd "$OUT"

for f in "${DRIVE}/${DRIVE}_sync.zip" "${DATE}_calib.zip"; do
    name=$(basename "$f")
    if [ ! -f "$name.done" ]; then
        echo "downloading $name ..."
        wget -c --tries=5 --progress=dot:giga "$BASE/$f"
        unzip -n -q "$name"
        touch "$name.done"
    fi
done

IMG="$OUT/$DATE/${DRIVE}_sync/image_02/data"
VELO="$OUT/$DATE/${DRIVE}_sync/velodyne_points/data"
echo "images:      $(ls "$IMG" | wc -l)  in $IMG"
echo "LiDAR scans: $(ls "$VELO" | wc -l)  in $VELO"
echo "calibration: $(ls "$OUT/$DATE"/calib_*.txt | xargs -n1 basename | tr '\n' ' ')"
echo
echo "Add this to make_chunks.py:   kitti=$IMG"
