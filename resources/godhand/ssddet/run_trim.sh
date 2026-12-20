#!/bin/bash


for fold_num in {1..5}; do
    echo "=== Processing fold $fold_num ==="

    python ~/thompson_yolo2coco.py \
        --input-dir /storage/thompson/fold_${fold_num}/ \
        --output-dir ~/ssddet/data/ \
        --name fold_${fold_num}

    python tools/train.py configs/COCO/NoiseBox/ENoiseBoxPLUS_r101_fpn_1x_coco.py \
        --seed 0 \
        --work-dir /storage/ssddet/trim_fold_${fold_num} \
        --cfg-options \
        data.train.ann_file="data/fold_${fold_num}/annotations/trimtrain.json" \
        data.train.img_prefix="data/fold_${fold_num}/train/" \
        data.val.ann_file="data/fold_${fold_num}/annotations/trimval.json" \
        data.val.img_prefix="data/fold_${fold_num}/val/" \
        data.test.ann_file="data/fold_${fold_num}/annotations/trimval.json" \
        data.test.img_prefix="data/fold_${fold_num}/val/"

    rm -rf ~/ssddet/data/fold_${fold_num}

    echo "=== Completed fold $fold_num ==="
done
