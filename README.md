# God-Hand

Official code for **God-Hand: An Egocentric Hand Tracking Framework for Inaccurate Bounding-Box Labels**.

Dae Hyeon Choe, Eunji Lim, Woojin Lee, Taejoon Park  
Seoul National University / Seoul National University Hospital

God-Hand was the first-place method in the hand-tracking task of the
[MICCAI 2025 Trauma THOMPSON Challenge](https://link.springer.com/chapter/10.1007/978-3-032-35046-6_8)
(hidden-test MOTA 0.5088).

## Overview

The pipeline runs per video:

1. **Glove classifier** (YOLO11s-cls) labels 24 uniformly sampled frames as glove or bare-hand,
   and the video is routed by majority vote (ties go to glove).
2. **Detection and tracking** for the routed condition:
   - Glove: YOLOv13-L + BoT-SORT
   - Bare-hand: SSD-Det + ByteTrack
3. **Box Trimmer** (training-time preprocessing) removes very small boxes to reduce label noise.

The entry point is `inference.py`, packaged as a Grand Challenge Docker algorithm.

## Repository layout

```
inference.py                     # end-to-end inference (challenge submission)
Dockerfile, requirements.txt     # container definition
do_build.sh, do_save.sh, ...     # build / test / export scripts
model/                           # tracker config; weights go here (see below)
training/                        # five-split training, validation and Box Trimmer
resources/godhand/
  glove_classifer/               # glove classifier inference
  ssddet/                        # SSD-Det detector and ByteTrack tracking script
  ByteTrack/                     # ByteTrack (MIT)
  yolov13/                       # YOLOv13 / Ultralytics (AGPL-3.0)
```

## Model weights

Trained weights have not been released yet. Once available, place them in
`model/a_tarball_subdirectory/`, which is mounted at `/opt/ml/model/` at runtime:

| File | Model |
|---|---|
| `yolov11s_glove_color_cls.pt` | Glove classifier |
| `yolov13l_model.pt` | YOLOv13-L hand detector |
| `ssddet.pth` | SSD-Det hand detector |
| `botsort.yaml` | BoT-SORT configuration (included) |

## Usage

The container expects two Python environments under `resources/settings/`
(`python38` for SSD-Det/ByteTrack, `python310` for the classifier) and a base image
named `godhand_miniconda_settings`.

```bash
./do_build.sh      # build the image
./do_test_run.sh   # run on test/input, write to test/output
./do_save.sh       # export the image for Grand Challenge
```

## Training

See [`training/README.md`](training/README.md) for the five-split experiments:
YOLOv13-L training, validation and BoT-SORT tracking, SSD-Det and Co-DETR with and
without the Box Trimmer, and the video-level splits used in the paper.

## Data

The Trauma THOMPSON dataset is available from
[Harvard Dataverse](https://doi.org/10.7910/DVN/V5BTRU). It is not redistributed here.

## Citation

```bibtex
@misc{choe2026godhand,
  title  = {God-Hand: An Egocentric Hand Tracking Framework for Inaccurate Bounding-Box Labels},
  author = {Choe, Dae Hyeon and Lim, Eunji and Lee, Woojin and Park, Taejoon},
  year   = {2026},
  note   = {Code: https://github.com/dablro12/GodHand}
}
```

## Third-party code

This repository includes modified copies of
[YOLOv13](https://github.com/iMoonLab/yolov13) (AGPL-3.0),
[ByteTrack](https://github.com/ifzhang/ByteTrack) (MIT) and
[SSD-Det](https://arxiv.org/abs/2307.12101) (built on MMDetection, Apache-2.0).
Each keeps its original license.
