import argparse
import os
import json
import cv2
import numpy as np
from time import time
from mmdet.apis import init_detector, inference_detector

# Config and checkpoint paths (adjust if needed)

# For Docker Conatiner
# CONFIG_FILE = '/opt/app/godhand/ssddet/configs/COCO/NoiseBox/ENoiseBoxPLUS_r101_fpn_1x_coco.py'
# CHECKPOINT_FILE = '/opt/app/godhand/results/ssddet.pth'

DEFAULT_FPS = 30  # fallback if actual FPS not found

# Arguments (can be updated here),     
# VIDEO_PATH = '../SAMPLE_VIDEO.mp4'  # Path to your video
SAMPLES = 200  # Number of samples to take
BATCH_SIZE = 2  # Number of frames to process at once
INTERVAL = None  # Time interval for sampling (None means using SAMPLES)
OUTPUT_JSON = True  # Always save JSON file

# Helper functions
def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h, confidence):
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    confidence = float(confidence)
    return [round(cx, 6), round(cy, 6), round(w, 6), round(h, 6), confidence]


def get_frame_number_mapping(video_path, num_samples=None, interval_sec=None):
    """실제 프레임 번호와 샘플링된 프레임 인덱스 매핑 생성"""
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    if interval_sec is not None:
        num_samples = int(duration_sec // interval_sec)

    if num_samples <= 0:
        raise ValueError("Number of samples must be greater than zero.")

    frame_indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=int)
    cap.release()
    
    return frame_indices

def process_results_with_frame_numbers(results, frame_shapes, frame_indices):
    """실제 프레임 번호를 포함한 결과 처리"""
    processed = {}
    for i, (result, shape, frame_idx) in enumerate(zip(results, frame_shapes, frame_indices)):
        frame_key = f"frame_{frame_idx}"  # 실제 프레임 번호 사용
        frame_h, frame_w = shape[:2]
        frame_result = {}

        for class_id in [0, 1]:  # Assuming class 0 = Left Hand, class 1 = Right Hand
            class_detections = result[class_id]
            if len(class_detections) == 0:
                continue  # No detection for this class

            # Take the detection with highest score
            top_detection = class_detections[np.argmax(class_detections[:, 4])]
            x1, y1, x2, y2, conf = top_detection
            yolo_bbox = xyxy_to_yolo(x1, y1, x2, y2, frame_w, frame_h, conf)
            frame_result[str(class_id)] = yolo_bbox

        processed[frame_key] = frame_result
    return processed


def process_results(results, frame_shapes):
    processed = {}
    for i, (result, shape) in enumerate(zip(results, frame_shapes)):
        frame_key = f"frame_{i}"
        frame_h, frame_w = shape[:2]
        frame_result = {}

        for class_id in [0, 1]:  # Assuming class 0 = Left Hand, class 1 = Right Hand
            class_detections = result[class_id]
            if len(class_detections) == 0:
                continue  # No detection for this class

            # Take the detection with highest score
            top_detection = class_detections[np.argmax(class_detections[:, 4])]
            x1, y1, x2, y2, conf = top_detection
            yolo_bbox = xyxy_to_yolo(x1, y1, x2, y2, frame_w, frame_h, conf)
            frame_result[str(class_id)] = yolo_bbox

        processed[frame_key] = frame_result
    return processed


def take_samples(video_path, num_samples=None, interval_sec=None):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    if interval_sec is not None:
        num_samples = int(duration_sec // interval_sec)

    if num_samples <= 0:
        raise ValueError("Number of samples must be greater than zero.")

    frame_indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=int)
    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()
        if success:
            frames.append(frame)
        else:
            print(f"[WARNING] Failed to read frame at index {idx}")

    cap.release()
    return frames


def run_inference(model, images):
    try:
        all_results = []
        for i in range(0, len(images), BATCH_SIZE):
            batch = images[i:i + BATCH_SIZE]
            batch_results = inference_detector(model, batch)
            all_results.extend(batch_results)
            print(f"[INFO] Processed batch {i//BATCH_SIZE + 1}/{(len(images) + BATCH_SIZE - 1)//BATCH_SIZE}")
        return all_results
    except Exception as e:
        raise RuntimeError(f"Failed during inference: {str(e)}")


def save_result(output_path, results):
    try:
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"[INFO] Results saved to {output_path}")
    except Exception as e:
        raise IOError(f"Failed to save results: {str(e)}")


def ssddet(
    VIDEO_PATH,
    OUTPUT_DIR,
    CHECKPOINT_FILE,
    CONFIG_FILE = '/opt/app/resources/godhand/ssddet/configs/COCO/NoiseBox/ENoiseBoxPLUS_r101_fpn_1x_coco.py'
):
    try:
        print(f"[INFO] Loading model...")
        model = init_detector(CONFIG_FILE, CHECKPOINT_FILE, device='cuda:0')

        print(f"[INFO] Sampling frames from {VIDEO_PATH}")
        frames = take_samples(VIDEO_PATH, num_samples=SAMPLES, interval_sec=INTERVAL)
        frame_shapes = [frame.shape for frame in frames]
        
        # 프레임 번호 매핑 생성
        frame_indices = get_frame_number_mapping(VIDEO_PATH, num_samples=SAMPLES, interval_sec=INTERVAL)

        print("[INFO] Beginning inference...")
        start_time = time()

        results = run_inference(model, frames)

        # 실제 프레임 번호를 포함한 결과 처리
        processed = process_results_with_frame_numbers(results, frame_shapes, frame_indices)

        elapsed = time() - start_time
        print(f"[INFO] Finished inference in {elapsed:.2f} seconds")

        if OUTPUT_JSON:
            output_dir = os.path.expanduser(OUTPUT_DIR)
            os.makedirs(output_dir, exist_ok=True)
            video_basename = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
            output_path = os.path.join(output_dir, f"{video_basename}_part_frame.json")
            save_result(output_path, processed)

        return processed  # Returning the result dictionary

    except Exception as e:
        print(f"[ERROR] {e}")
        # 에러 발생 시 빈 결과 반환
        return {}

from argparse import ArgumentParser
if __name__ == "__main__":
    OUTPUT_DIR = '/opt/app/resources/godhand/ssddet/output'  # Directory to save JSON results
    
    parser = ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()
    
    video_path = args.video_path
    output_dir = args.output_dir
    
    processed_result = ssddet(video_path, output_dir)
    # JSON으로 출력 (중요!)
    # this format is 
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
  

