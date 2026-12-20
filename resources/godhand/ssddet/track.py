import json
import cv2
import numpy as np
import sys 
import os
from time import time
    
sys.path.insert(0, "/opt/app/resources/godhand")
sys.path.insert(0, "/opt/app/resources/godhand/ByteTrack")

try:
    from ByteTrack.yolox.tracker.byte_tracker import BYTETracker
except ImportError:
    # Alternative import path
    try:
        from yolox.tracker.byte_tracker import BYTETracker
    except ImportError:
        # Last resort - check if ByteTrack directory exists
        bytetrack_path = "/opt/app/resources/godhand/ByteTrack"
        if os.path.exists(bytetrack_path):
            sys.path.insert(0, bytetrack_path)
            from yolox.tracker.byte_tracker import BYTETracker
        else:
            raise ImportError("ByteTrack module not found. Please check the installation path.")


# 🎭 Class mapping
CLASS_NAMES = { "0": "left", "1": "right" }

def ssddet_track(VIDEO_PATH, DETECTION_JSON_PATH, OUTPUT_DIR):
    """
    tracker : 
    """ 
    # 1. Load video info (resolution, frame count)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    FPS = cap.get(cv2.CAP_PROP_FPS)
    WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # # 2. Load detections
    with open(DETECTION_JSON_PATH, "r") as f:
        raw_detections = json.load(f)

    # 3. ByteTrack arguments
    class TrackerArgs:
        track_thresh = 0.5
        track_buffer = 30
        match_thresh = 0.8
        aspect_ratio_thresh = 1.6
        min_box_area = 10
        mot20 = False

    # 4. Run tracking per class
    all_tracks = []

    for class_id_str, class_name in CLASS_NAMES.items():
        tracker = BYTETracker(TrackerArgs())
        global_track_id = 0  # Track ID counter (per class)

        # Mapping internal ByteTrack IDs → consistent global IDs
        track_id_map = {}

        for frame_idx in range(TOTAL_FRAMES):
            frame_key = f"frame_{frame_idx}"
            if frame_key not in raw_detections or class_id_str not in raw_detections[frame_key]:
                dets_array = np.empty((0, 5), dtype=np.float32)
            else:
                det = raw_detections[frame_key][class_id_str]  # This is already the [x,y,w,h,conf] array
                det_list = []

                # Direct unpacking of the detection values
                x_c, y_c, w, h, score = det
                
                x_c *= WIDTH
                y_c *= HEIGHT
                w *= WIDTH
                h *= HEIGHT
                x1 = x_c - w / 2
                y1 = y_c - h / 2
                x2 = x_c + w / 2
                y2 = y_c + h / 2
                det_list.append([x1, y1, x2, y2, score])

                dets_array = np.array(det_list, dtype=np.float32)

            info_img = [HEIGHT, WIDTH]
            img_size = (HEIGHT, WIDTH)

            online_targets = tracker.update(dets_array, info_img, img_size)

            for target in online_targets:
                tlwh = target.tlwh  # [x, y, w, h]
                score = target.score
                byte_id = target.track_id

                # Map ByteTrack internal ID to a consistent ID
                if byte_id not in track_id_map:
                    global_track_id += 1
                    track_id_map[byte_id] = global_track_id

                track_id = track_id_map[byte_id]

                x1 = tlwh[0]
                y1 = tlwh[1]
                x2 = x1 + tlwh[2]
                y2 = y1 + tlwh[3]

                box_name = f"{class_name}_{frame_idx:06d}"

                # Ensure coordinates are integers
                x1 = int(x1)
                y1 = int(y1)
                x2 = int(x2)
                y2 = int(y2)

                corners = [
                    [x1, y2, 0.5],  # bottom-left
                    [x2, y2, 0.5],  # bottom-right
                    [x2, y1, 0.5],  # top-right
                    [x1, y1, 0.5],  # top-left
                ]

                all_tracks.append({
                    "name": box_name,
                    "corners": corners
                })


    # 5. Write output JSON
    output_data = {
        "name": "Regions of interest",
        "type": "Multiple 2D bounding boxes",
        "boxes": all_tracks,
        "version": {"major": 1, "minor": 0}
    }

    with open(os.path.join(OUTPUT_DIR, f"{VIDEO_PATH.split('/')[-1].split('.')[0]}_byte_track.json"), "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"RESULT_JSON:", json.dumps(output_data))
    return output_data


import argparse
def main():
    parser = argparse.ArgumentParser(description='ByteTrack 기반 객체 추적')
    parser.add_argument('--video_path', type=str, 
                       help='비디오 파일 경로')
    parser.add_argument('--detection_json_path', type=str,
                       help='입력 감지 JSON 파일 경로 : Full Frame Only!!!')
    parser.add_argument('--output_dir', type=str, default="/opt/app/resources/godhand/ssddet/output",
                       help='출력 디렉토리 경로')
    args = parser.parse_args()
    
    VIDEO_PATH = args.video_path
    DETECTION_JSON_PATH = args.detection_json_path
    OUTPUT_DIR = args.output_dir
    
    ssddet_track(VIDEO_PATH, DETECTION_JSON_PATH, OUTPUT_DIR)

if __name__ == "__main__":
    main()
