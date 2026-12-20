import os
import json
import cv2
import numpy as np
from time import time
from mmdet.apis import init_detector, inference_detector

# Config and checkpoint paths
def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h, confidence):
    """Convert bbox from [x1,y1,x2,y2] to YOLO [x_center,y_center,width,height]"""
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return [round(cx, 6), round(cy, 6), round(w, 6), round(h, 6), float(confidence)]


def process_frame(frame, model, frame_idx):
    """Process a single frame and return detections in YOLO format"""
    frame_h, frame_w = frame.shape[:2]
    result = inference_detector(model, frame)
    frame_result = {}

    # For each class (0=Left Hand, 1=Right Hand), keep highest confidence detection
    for class_id in [0, 1]:
        class_detections = result[class_id]
        if len(class_detections) == 0:
            continue

        # Get highest confidence detection
        top_detection = class_detections[np.argmax(class_detections[:, 4])]
        x1, y1, x2, y2, conf = top_detection
        yolo_bbox = xyxy_to_yolo(x1, y1, x2, y2, frame_w, frame_h, conf)
        frame_result[str(class_id)] = yolo_bbox

    return frame_result


def ssddet(
    video_path,
    output_dir,
    CHECKPOINT_FILE,
    CONFIG_FILE = '/opt/app/resources/godhand/ssddet/configs/COCO/NoiseBox/ENoiseBoxPLUS_r101_fpn_1x_coco.py',

):
    """
    Process video with SSDDet model and return frame-by-frame hand detections.
    Args:
        video_path: Path to input video
        save_json: Whether to save results to JSON file
    Returns:
        Dictionary with detections in YOLO format
    """
    try:
        # Initialize model
        print("[INFO] Loading model...")
        model = init_detector(CONFIG_FILE, CHECKPOINT_FILE, device='cuda:0')

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Failed to open video: {video_path}")

        results = {}
        frame_idx = 0
        print("[INFO] Processing frames...")
        start_time = time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame and add to results
            frame_result = process_frame(frame, model, frame_idx)
            results[f"frame_{frame_idx}"] = frame_result
            
            if frame_idx % 100 == 0:
                print(f"[INFO] Processed {frame_idx} frames...")
            frame_idx += 1

        cap.release()
        elapsed = time() - start_time
        print(f"[INFO] Processed {frame_idx} frames in {elapsed:.2f} seconds")

        # Save results if requested
        os.makedirs(output_dir, exist_ok=True)
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(output_dir, f"{video_basename}_all_frame.json")
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"[INFO] Results saved to {output_path}")

        return results

    except Exception as e:
        print(f"[ERROR] {e}")
        return {}


from argparse import ArgumentParser
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="/opt/app/resources/godhand/ssddet/output")
    args = parser.parse_args()
    
    processed_result = ssddet(args.video_path, args.output_dir)
    
    # Output format:
    # {
    #   "frame_0": {
    #     "0": [cx, cy, w, h, conf],  # Left hand
    #     "1": [cx, cy, w, h, conf]   # Right hand
    #   },
    #   "frame_1": { ... }
    # }
# {
#   "frame_0": {
#     "0": [
#       0.361973,
#       0.718336,
#       0.12536,
#       0.266279,
#       0.9928580522537231
#     ],
#     "1": [
#       0.363807,
#       0.715224,
#       0.130599,
#       0.267372,
#       0.20103347301483154
#     ]
#   },
#   "frame_1": {
#     "0": [
#       0.373692, # x1_norm
#       0.672859, # y1_norm
#       0.106987, # x2_norm
#       0.24594, # y2_norm
#       0.9987263083457947 # confidence
#     ],
#     "1": [
#       0.700936, # x1_norm
#       0.526252, # y1_norm
#       0.148971, # x2_norm
#       0.293244, # y2_norm
#       0.9983670115470886 # confidence
#     ]
#   },
  


