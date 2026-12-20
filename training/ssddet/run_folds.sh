#!/usr/bin/env bash
# Train SSD-Det on the five folds, with or without the Box Trimmer.
#   DATA_ROOT=/path/to/yolo_folds WORK_ROOT=/path/to/work bash training/ssddet/run_folds.sh [--trim]
# DATA_ROOT must contain fold_1 ... fold_5 in YOLO layout (see training/prepare_coco.py).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${DATA_ROOT:?set DATA_ROOT}"
: "${WORK_ROOT:?set WORK_ROOT}"
TRIM=""; [ "${1:-}" = "--trim" ] && TRIM="trim"

cd "$REPO/resources/godhand/ssddet"
for k in 1 2 3 4 5; do
    echo "=== SSD-Det fold $k ${TRIM:+(Box Trimmer)} ==="
    python "$REPO/training/prepare_coco.py" --input-dir "$DATA_ROOT/fold_$k" --output-dir data --name "fold_$k"
    python tools/train.py "$REPO/training/configs/ssddet_ENoiseBoxPLUS_r101_fpn_1x_coco.py" \
        --seed 0 \
        --work-dir "$WORK_ROOT/ssddet/${TRIM:+trim_}fold_$k" \
        --cfg-options \
        data.train.ann_file="data/fold_$k/annotations/${TRIM}train.json" \
        data.train.img_prefix="data/fold_$k/train/" \
        data.val.ann_file="data/fold_$k/annotations/${TRIM}val.json" \
        data.val.img_prefix="data/fold_$k/val/" \
        data.test.ann_file="data/fold_$k/annotations/${TRIM}val.json" \
        data.test.img_prefix="data/fold_$k/val/"
done
