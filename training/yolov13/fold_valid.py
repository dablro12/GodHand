"""Validate the best checkpoint of each fold and write per-fold and mean metrics."""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

VAL_ARGS = {"imgsz": 640, "batch": 8, "conf": 0.25, "iou": 0.6, "save_json": True, "plots": True, "seed": 42}


def validate_fold(run_dir, data_dir, fold, device):
    fold_dir = Path(run_dir) / f"fold_{fold}"
    results = YOLO(str(fold_dir / "weights" / "best.pt")).val(
        project=str(fold_dir),
        name="val",
        exist_ok=True,
        data=f"{data_dir}/fold_{fold}/data.yaml",
        device=device,
        **VAL_ARGS,
    )
    metrics = pd.DataFrame(results.summary()).rename_axis("index_class").reset_index()
    metrics.insert(0, "fold", fold)
    metrics.to_csv(fold_dir / "metrics.csv", index=False)
    return metrics


def summarize(per_fold):
    table = pd.concat(per_fold, ignore_index=True)
    mean = table.groupby("index_class").mean(numeric_only=True).reset_index().assign(fold="mean")
    return pd.concat([table, mean], ignore_index=True).round(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/detect/yolov13l_kfold")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    summary = summarize([validate_fold(args.run_dir, args.data_dir, k, args.device) for k in args.folds])
    summary.to_csv(Path(args.run_dir) / "metrics_all_folds.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
