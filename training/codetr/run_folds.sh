#!/usr/bin/env bash
# Train Co-DETR (Co-DINO, ViT-L) on the five folds, with or without the Box Trimmer.
#   CODETR_ROOT=/path/to/Co-DETR DATA_ROOT=/path/to/yolo_folds WORK_ROOT=/path/to/work \
#       bash training/codetr/run_folds.sh [--trim]
# CODETR_ROOT is a checkout of https://github.com/Sense-X/Co-DETR with the pretrained
# weights at pretrained/pytorch_model.pth and pretrained/pytorch_model.bin.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${CODETR_ROOT:?set CODETR_ROOT}"
: "${DATA_ROOT:?set DATA_ROOT}"
: "${WORK_ROOT:?set WORK_ROOT}"
TRIM=""; [ "${1:-}" = "--trim" ] && TRIM="trim"

cd "$CODETR_ROOT"
for k in 1 2 3 4 5; do
    echo "=== Co-DETR fold $k ${TRIM:+(Box Trimmer)} ==="
    python "$REPO/training/prepare_coco.py" --input-dir "$DATA_ROOT/fold_$k" --output-dir data --name "fold_$k"
    python tools/train.py "$REPO/training/configs/co_dino_finetune.py" \
        --seed 0 \
        --work-dir "$WORK_ROOT/Co-DETR/${TRIM:+trim_}fold_$k" \
        --cfg-options \
        data.train.ann_file="data/fold_$k/annotations/${TRIM}train.json" \
        data.train.img_prefix="data/fold_$k/train/" \
        data.val.ann_file="data/fold_$k/annotations/${TRIM}val.json" \
        data.val.img_prefix="data/fold_$k/val/" \
        data.test.ann_file="data/fold_$k/annotations/${TRIM}val.json" \
        data.test.img_prefix="data/fold_$k/val/"
done
