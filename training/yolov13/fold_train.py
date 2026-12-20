"""Train YOLOv13 on each cross-validation fold (settings used for YOLOv13-L in the paper).

Requires the vendored YOLOv13 package: pip install -e resources/godhand/yolov13
"""
import argparse

from ultralytics import YOLO

HYPERPARAMS = {
    "epochs": 30,
    "patience": 5,
    "imgsz": 640,
    "batch": 16,
    "cache": True,
    "workers": 16,
    "seed": 42,
    "plots": True,
    "scale": 0.9,
    "mosaic": 1.0,
    "mixup": 0.15,  # YOLOv13-X used 0.2
    "copy_paste": 0.5,  # YOLOv13-X used 0.6
}


def train_fold(weights, data_dir, fold, device, project):
    return YOLO(weights, task="detect").train(
        project=project,
        name=f"fold_{fold}",
        exist_ok=True,
        data=f"{data_dir}/fold_{fold}/data.yaml",
        device=device,
        **HYPERPARAMS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", default="yolov13l.pt")
    parser.add_argument("--data-dir", required=True, help="folder containing fold_1 ... fold_5, each with data.yaml")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/detect/yolov13l_kfold")
    args = parser.parse_args()

    list(map(lambda k: train_fold(args.weights, args.data_dir, k, args.device, args.project), args.folds))


if __name__ == "__main__":
    main()
