"""Convert one YOLO-format fold to COCO annotations and apply the Box Trimmer.

Input layout (one fold):
    <input-dir>/images/{train,valid}/<video>_frame_<n>.jpg
    <input-dir>/labels/{train,valid}/<video>_frame_<n>.txt   # "cls cx cy w h", normalized

Output layout (consumed by training/ssddet and training/codetr):
    <output-dir>/<name>/{train,val}/                          # symlinks to the image folders
    <output-dir>/<name>/annotations/{train,val}.json          # all boxes
    <output-dir>/<name>/annotations/trim{train,val}.json      # after the Box Trimmer

Box Trimmer: within each video, boxes whose normalized area (w * h) is below the
q-th percentile of that video's boxes are discarded (q = 5 in the paper).
"""
import argparse
import json
import re
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image

CATEGORIES = [{"id": 0, "name": "left_hand"}, {"id": 1, "name": "right_hand"}]
SPLITS = {"train": "train", "val": "valid"}
FRAME_SEP = re.compile(r"_frames?_")


def video_of(file_name):
    stem = Path(file_name).stem
    return FRAME_SEP.split(stem)[0] if FRAME_SEP.search(stem) else stem.rsplit("_", 1)[0]


def read_labels(path):
    rows = [line.split() for line in path.read_text().splitlines()] if path.exists() else []
    return [(int(r[0]), *map(float, r[1:])) for r in rows if len(r) == 5]


def image_record(index, path):
    width, height = Image.open(path).size
    return {"id": index, "file_name": path.name, "width": width, "height": height, "video": video_of(path.name)}


def box_record(image, label):
    cls, cx, cy, w, h = label
    W, H = image["width"], image["height"]
    return {
        "image_id": image["id"],
        "category_id": cls,
        "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H],
        "area": w * W * h * H,
        "norm_area": w * h,
        "iscrowd": 0,
    }


def to_coco(image_dir, label_dir):
    images = [image_record(i, p) for i, p in enumerate(sorted(image_dir.glob("*.jpg")))]
    boxes = [
        box_record(img, lab)
        for img in images
        for lab in read_labels(label_dir / f"{Path(img['file_name']).stem}.txt")
    ]
    annotations = [{**b, "id": i} for i, b in enumerate(boxes)]
    return {"images": images, "annotations": annotations, "categories": CATEGORIES}


def trim(coco, q=5.0):
    video = {img["id"]: img["video"] for img in coco["images"]}
    key = lambda ann: video[ann["image_id"]]
    cutoff = {
        v: np.percentile([a["norm_area"] for a in group], q)
        for v, group in groupby(sorted(coco["annotations"], key=key), key=key)
    }
    kept = [a for a in coco["annotations"] if a["norm_area"] >= cutoff[key(a)]]
    return {**coco, "annotations": kept}


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src.resolve(), target_is_directory=True)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def prepare_split(input_dir, out_dir, split, yolo_split, q):
    link(input_dir / "images" / yolo_split, out_dir / split)
    coco = to_coco(input_dir / "images" / yolo_split, input_dir / "labels" / yolo_split)
    trimmed = trim(coco, q)
    write_json(out_dir / "annotations" / f"{split}.json", coco)
    write_json(out_dir / "annotations" / f"trim{split}.json", trimmed)
    return split, len(coco["annotations"]), len(trimmed["annotations"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--percentile", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = args.output_dir / args.name
    summary = [prepare_split(args.input_dir, out_dir, s, y, args.percentile) for s, y in SPLITS.items()]
    list(map(lambda r: print(f"{args.name} {r[0]}: {r[1]} boxes -> {r[2]} after trimming"), summary))


if __name__ == "__main__":
    main()
