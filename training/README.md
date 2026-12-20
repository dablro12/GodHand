# Training and cross-validation

Scripts for the five-split experiments in the paper. The video-level splits of the
20 training videos are in [`folds.json`](folds.json). Parts of the original pipeline were
not retained (see Notes), so these scripts are a partial re-implementation and results
may differ from the paper.

## Data preparation

Export each fold in YOLO layout, using the videos listed in `folds.json`:

```
<DATA_ROOT>/fold_k/
  data.yaml
  images/{train,valid}/<video>_frame_<n>.jpg
  labels/{train,valid}/<video>_frame_<n>.txt    # "cls cx cy w h", 0 = left hand, 1 = right hand
```

[`prepare_coco.py`](prepare_coco.py) converts one fold to COCO for SSD-Det and Co-DETR and
writes both the full labels (`train.json`, `val.json`) and the Box Trimmer output
(`trimtrain.json`, `trimval.json`). The Box Trimmer drops, within each video, boxes whose
normalized area is below the 5th percentile (`--percentile`).

## YOLOv13-L

```bash
pip install -e resources/godhand/yolov13
python training/yolov13/fold_train.py --weights yolov13l.pt --data-dir $DATA_ROOT
python training/yolov13/fold_valid.py --data-dir $DATA_ROOT
python training/yolov13/track_folds.py --video-dir /path/to/videos   # BoT-SORT tracking
```

## SSD-Det

Run inside the SSD-Det environment (Python 3.8, mmcv-full 1.3.18):

```bash
DATA_ROOT=... WORK_ROOT=... bash training/ssddet/run_folds.sh           # without Box Trimmer
DATA_ROOT=... WORK_ROOT=... bash training/ssddet/run_folds.sh --trim    # with Box Trimmer
```

## Co-DETR (Box Trimmer ablation)

```bash
CODETR_ROOT=... DATA_ROOT=... WORK_ROOT=... bash training/codetr/run_folds.sh [--trim]
```

## Configs

[`configs/`](configs) holds the configs saved by the original runs
(`ssddet_ENoiseBoxPLUS_r101_fpn_1x_coco.py` for SSD-Det, `co_dino_finetune.py` for Co-DETR).
Data paths and work directories are overridden on the command line by the run scripts.

## Notes

- The original label converter was not retained; `prepare_coco.py` re-implements it from the
  rule described in the paper.
- The glove classifier (YOLO11s-cls) was trained with Ultralytics (5 epochs, batch 256,
  image size 224, from the checkpoint arguments); its training script was not retained.
- The SSD-Det settings differed between splits; `configs/` holds the Split 1 configuration only.
- No MOTA/MOTP evaluation script is included.
