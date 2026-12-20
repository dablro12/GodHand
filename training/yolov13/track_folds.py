"""Run YOLOv13-L + BoT-SORT on the validation videos of each fold.

Writes one JSON per video in the challenge output format ("Multiple 2D bounding boxes"),
plus the processing time, to <output-dir>/output_fold_<k>/.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

HAND = {0: "left", 1: "right"}


def corners(x, y, w, h):
    return [[x, y + h, 0.5], [x + w, y + h, 0.5], [x + w, y, 0.5], [x, y, 0.5]]


def frame_boxes(result, frame_idx):
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    return [
        {"name": f"{HAND[int(c)]}_{frame_idx:06d}", "corners": corners(cx - w / 2, cy - h / 2, w, h)}
        for (cx, cy, w, h), c in zip(boxes.xywh.cpu().tolist(), boxes.cls.cpu().tolist())
    ]


def frames(video_path):
    cap = cv2.VideoCapture(str(video_path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def track_video(model_path, video_path, tracker):
    model = YOLO(str(model_path))
    boxes = [
        box
        for idx, frame in enumerate(frames(video_path))
        for box in frame_boxes(model.track(frame, persist=True, tracker=tracker, verbose=False)[0], idx)
    ]
    return {
        "name": "Regions of interest",
        "type": "Multiple 2D bounding boxes",
        "boxes": boxes,
        "version": {"major": 1, "minor": 0},
    }


def run_video(model_path, video_path, tracker, out_dir):
    start = time.time()
    result = track_video(model_path, video_path, tracker)
    elapsed = time.time() - start
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{video_path.name}.json").write_text(json.dumps(result, indent=4))
    (out_dir / f"{video_path.name}_running_time.json").write_text(json.dumps({"yolov13-Large": elapsed}, indent=4))
    return video_path.name, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/detect/yolov13l_kfold"))
    parser.add_argument("--folds-json", type=Path, default=Path(__file__).resolve().parents[1] / "folds.json")
    parser.add_argument("--tracker", default="botsort.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/yolov13l_tracker"))
    args = parser.parse_args()

    folds = json.loads(args.folds_json.read_text())
    jobs = [
        (args.run_dir / fold / "weights" / "best.pt", args.video_dir / f"{video}.mp4", args.output_dir / f"output_{fold}")
        for fold, split in folds.items()
        for video in split["valid"]
    ]
    list(map(lambda j: print("%s: %.1fs" % run_video(j[0], j[1], args.tracker, j[2])), jobs))


if __name__ == "__main__":
    main()
