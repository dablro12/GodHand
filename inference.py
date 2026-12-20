"""
The following is a simple example algorithm.

It is meant to run within a container.

To run the container locally, you can call the following bash script:

  ./do_test_run.sh

This will start the inference and reads from ./test/input and writes to ./test/output

To save the container and prep it for upload to Grand-Challenge.org you can call:

  ./do_save.sh

Any container that shows the same behaviour will do, this is purely an example of how one COULD do it.

Reference the documentation to get details on the runtime environment on the platform:
https://grand-challenge.org/documentation/runtime-environment/

Happy programming!
"""

from pathlib import Path
import cv2
import random
import os 
# import numpy as np 
import time
import subprocess
import sys 
import os
import torch
from ultralytics import YOLO
from glob import glob
import json
import shutil
import numpy as np 
# Fix random seeds for reproducibility
random.seed(42)
np.random.seed(42)

#%% Settings
RESOURCE_PATH = Path("resources")

# [DEBUG] ALTER PATH
INPUT_PATH = Path("/input") # for challenge
OUTPUT_PATH = Path("/output") # for challenge
# INPUT_PATH = Path("/opt/app/resources/test/input/interf0") # <-- for debug
# OUTPUT_PATH = Path("/opt/app/resources/test/output/interf0") # <-- for debug
TEMP_PATH = Path("/tmp")
os.makedirs(f"{TEMP_PATH}/sam2/output", exist_ok=True)
os.makedirs(f"{TEMP_PATH}/ssddet/output", exist_ok=True)
os.makedirs(f"{TEMP_PATH}/codetr/output", exist_ok=True)
os.makedirs(f"{TEMP_PATH}/glove_classifer/output", exist_ok=True)


def run():
    # The key is a tuple of the slugs of the input sockets
    interface_key = get_interface_key()

    # Lookup the handler for this particular set of sockets (i.e. the interface)
    handler = {
        ("life-saving-procedure",): interf0_handler,
    }[interface_key]

    # Call the handler
    return handler()
def show_model_dir_tree(directory, prefix="", max_depth=5, current_depth=0):
    """Recursively show directory tree structure with permissions"""
    if current_depth >= max_depth:
        return
    
    try:
        items = sorted(directory.iterdir())
        for i, item in enumerate(items):
            is_last = i == len(items) - 1
            current_prefix = "└── " if is_last else "├── "
            
            # Get permissions
            try:
                permissions = oct(item.stat().st_mode)[-3:]
                permissions_str = f" [{permissions}]"
            except:
                permissions_str = " [???]"
            
            print(f"{prefix}{current_prefix}{item.name}{permissions_str}")
            
            if item.is_dir() and current_depth < max_depth - 1:
                next_prefix = prefix + ("    " if is_last else "│   ")
                show_model_dir_tree(item, next_prefix, max_depth, current_depth + 1)
    except PermissionError:
        print(f"{prefix}    [Permission Denied]")
    except Exception as e:
        print(f"{prefix}    [Error: {e}]")

def interf0_handler():
    # # Some additional resources might be required, include these in one of two ways.
    # _show_torch_cuda_info() # Cuda Info 
    # # Option 2: upload them as a separate tarball to Grand Challenge (go to your Algorithm > Models). The resources in the tarball will be extracted to `model_dir` at runtime.
    model_dir = Path("/opt/ml/model")
    # Debug: Show all files and directories in model_dir
    if model_dir.exists():
        # print("Resource Directory")
        # show_model_dir_tree(RESOURCE_PATH)
        # print("-" * 50)
        # print("Temp Directory")
        # show_model_dir_tree(TEMP_PATH)
        print("-" * 50)
        print("Model Directory")
        show_model_dir_tree(model_dir)

    else:
        print(f"Model directory does not exist: {model_dir}")
    print("-" * 50)
    
    with open(
        model_dir / "a_tarball_subdirectory" / "some_tarball_resource.txt", "r"
    ) as f:
        print(f.read())

    # 1. Read the input video
    video_path = str(INPUT_PATH / "life-saving-procedure.mp4") # [Default]

    # 2. TODO 여기 아래서만 건드리기
    total_start_time = time.time()
    output_hands, running_time = custom_hand_tracker(video_path)
    total_end_time = time.time()
    
    # ㅇ임시 파일들 제거 
    print(f"\033[42m\033[37m[총 소요시간] {total_end_time - total_start_time:.2f} seconds\033[0m")
    for output_dir in glob("/tmp/*/output"): # TEMP FIle Remover
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
            print(f"\033[41m\033[37m임시 파일 제거됨: {output_dir}\033[0m")

    # print("\n\n\n output 결과")
    # print(output_hands)
    # 3. Save your output
    write_json_file(location=OUTPUT_PATH / "hands.json", content=output_hands) # Default
    # write_json_file(location=OUTPUT_PATH / "running_time.json", content=running_time) # Default
    
    return 0

def coco_to_custom_box(bbox, hand_label, frame_idx):
    """
    Convert COCO bbox [x, y, w, h] to custom corner format.
    Adds z=0.5 to each corner.
    """
    x, y, w, h = bbox
    corners = [
        [x, y + h, 0.5],       # bottom-left
        [x + w, y + h, 0.5],   # bottom-right
        [x + w, y, 0.5],       # top-right
        [x, y, 0.5]            # top-left
    ]
    return {
        "name": f"{hand_label}_{frame_idx:06d}",
        "corners": corners
    }

def save_det_result_json(det_result_json, save_path):
    with open(save_path, "w") as f:
        json.dump(det_result_json, f)
    return save_path

#TODO Our Custom Code 
def convert_sam2_to_custom_format(seg_bbox_yolo_txt_files, video_path):
    """SAM2 txt 결과를 custom 형식으로 변환"""
    # 비디오 크기 가져오기
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    custom_results = {
        "name": "Regions of interest",
        "type": "Multiple 2D bounding boxes",
        "boxes": [],
        "version": {"major": 1, "minor": 0}
    }
    
    for result_txt in seg_bbox_yolo_txt_files:
        # 파일명에서 프레임 번호 추출 (frame_01949.txt -> 1949)
        frame_idx = int(os.path.basename(result_txt).split('_')[1].split('.')[0])
        
        with open(result_txt, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                    
                class_id, x_center_norm, y_center_norm, w_norm, h_norm = map(float, parts)
                
                # 정규화된 좌표를 픽셀 좌표로 변환
                x_center = x_center_norm * width
                y_center = y_center_norm * height
                w = w_norm * width
                h = h_norm * height
                
                # 중심점 좌표를 좌상단 좌표로 변환
                x = x_center - w / 2
                y = y_center - h / 2
                
                # corners 형식으로 변환 (bottom-left, bottom-right, top-right, top-left)
                corners = [
                    [int(x), int(y + h), 0.5],       # bottom-left
                    [int(x + w), int(y + h), 0.5],   # bottom-right
                    [int(x + w), int(y), 0.5],       # top-right
                    [int(x), int(y), 0.5]            # top-left
                ]
                
                # class_id로 left/right 구분 (0: left, 1: right)
                hand_label = "left" if int(class_id) == 0 else "right"
                
                custom_results["boxes"].append({
                    "name": f"{hand_label}_{frame_idx:06d}",
                    "corners": corners
                })
    
    return custom_results
def yolo_detect(video_path):
    results_data = {
        "name": "Regions of interest",
        "type": "Multiple 2D bounding boxes", 
        "boxes": [],
        "version": {"major": 1, "minor": 0}
    }
    # GPU 디바이스 설정 및 모델 최적화
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = YOLO(str("/opt/ml/model/a_tarball_subdirectory/yolov13l_model.pt"))
    model.to(device)
    
    # 모델 추론 최적화 설정
    model.overrides['conf'] = 0.25  # 신뢰도 임계값 설정
    model.overrides['iou'] = 0.45   # IoU 임계값 설정
    
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    
    # 프레임 크기 미리 계산
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 배치 처리를 위한 프레임 버퍼
    batch_size = 4  # GPU 메모리에 따라 조정 가능
    frame_buffer = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break 

        frame_buffer.append((frame, frame_idx))
        
        # 배치 처리 또는 마지막 프레임 처리
        if len(frame_buffer) >= batch_size or frame_idx == total_frames - 1:
            # 배치로 프레임 처리
            frames = [f[0] for f in frame_buffer]
            frame_indices = [f[1] for f in frame_buffer]
            
            # 배치 추론 (가능한 경우)
            if len(frames) > 1:
                try:
                    # YOLO는 배치 처리를 지원하므로 여러 프레임을 한번에 처리
                    results = model.track(frames, persist=True, 
                                        tracker="/opt/ml/model/a_tarball_subdirectory/botsort.yaml", 
                                        verbose=False, device=device)
                    
                    # 각 프레임의 결과 처리
                    for result, frame_idx_batch in zip(results, frame_indices):
                        if result.boxes is not None and len(result.boxes) > 0:
                            # GPU에서 직접 처리하여 CPU 이동 최소화
                            boxes = result.boxes.xywh  # GPU에 유지
                            track_ids = result.boxes.id if result.boxes.id is not None else []
                            classes = result.boxes.cls
                            
                            # 벡터화된 연산으로 성능 향상
                            if len(boxes) > 0:
                                # xywh를 xyxy로 벡터화된 변환
                                x_centers, y_centers, widths, heights = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
                                x_coords = (x_centers - widths / 2).int()
                                y_coords = (y_centers - heights / 2).int()
                                
                                # 클래스별 라벨 결정 (파이썬 매핑)
                                class_ids = classes.int().tolist()
                                
                                # 결과 생성
                                for i in range(len(boxes)):
                                    bbox = [x_coords[i].item(), y_coords[i].item(), 
                                            widths[i].int().item(), heights[i].int().item()]
                                    hand_label = "left" if class_ids[i] == 0 else "right"
                                    results_data["boxes"].append(coco_to_custom_box(bbox, hand_label, frame_idx_batch))
                except:
                    # 배치 처리 실패 시 개별 처리
                    for frame, frame_idx_batch in zip(frames, frame_indices):
                        result = model.track(frame, persist=True, 
                                            tracker="/opt/ml/model/a_tarball_subdirectory/botsort.yaml", 
                                            verbose=False, device=device)
                        
                        if result[0].boxes is not None and len(result[0].boxes) > 0:
                            boxes = result[0].boxes.xywh
                            track_ids = result[0].boxes.id if result[0].boxes.id is not None else []
                            classes = result[0].boxes.cls
                            
                            if len(boxes) > 0:
                                x_centers, y_centers, widths, heights = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
                                x_coords = (x_centers - widths / 2).int()
                                y_coords = (y_centers - heights / 2).int()
                                class_ids = classes.int().tolist()
                                
                                for i in range(len(boxes)):
                                    bbox = [x_coords[i].item(), y_coords[i].item(), 
                                            widths[i].int().item(), heights[i].int().item()]
                                    hand_label = "left" if class_ids[i] == 0 else "right"
                                    results_data["boxes"].append(coco_to_custom_box(bbox, hand_label, frame_idx_batch))
            else:
                # 단일 프레임 처리
                result = model.track(frames[0], persist=True, 
                                    tracker="/opt/ml/model/a_tarball_subdirectory/botsort.yaml", 
                                    verbose=False, device=device)
                
                if result[0].boxes is not None and len(result[0].boxes) > 0:
                    boxes = result[0].boxes.xywh
                    track_ids = result[0].boxes.id if result[0].boxes.id is not None else []
                    classes = result[0].boxes.cls
                    
                    if len(boxes) > 0:
                        x_centers, y_centers, widths, heights = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
                        x_coords = (x_centers - widths / 2).int()
                        y_coords = (y_centers - heights / 2).int()
                        class_ids = classes.int().tolist()
                        
                        for i in range(len(boxes)):
                            bbox = [x_coords[i].item(), y_coords[i].item(), 
                                    widths[i].int().item(), heights[i].int().item()]
                            hand_label = "left" if class_ids[i] == 0 else "right"
                            results_data["boxes"].append(coco_to_custom_box(bbox, hand_label, frame_indices[0]))
            
            frame_buffer.clear()
        
        frame_idx += 1
        
    cap.release()
    
    return None, results_data

def detect_hand_tracker(video_path, mode, full_frame_mode = False):
    if full_frame_mode:
        main_file_name = "main_all_frame.py"
    else:
        main_file_name = "main.py"
    print(f"[INFO] Detection Model : {mode}")
    # ssddet 환경에서 main.py 실행 - 올바른 방법
    if mode == "ssddet":
        cmd = [
            "/opt/app/resources/settings/python38/bin/python",
            f"/opt/app/resources/godhand/ssddet/{main_file_name}",
            "--video_path", video_path,
            "--output_dir", f"{TEMP_PATH}/ssddet/output",
            "--batch_size", "32", # default 8 
            "--model_path", "/opt/ml/model/a_tarball_subdirectory/ssddet.pth"
        ]
    elif mode == "codetr":
        cmd = [
            "/opt/app/resources/settings/python38/bin/python",
            f"/opt/app/resources/godhand/codetr/{main_file_name}",
            "--video_path", video_path,
            "--output_dir", f"{TEMP_PATH}/codetr/output",
            "--model_path", "/opt/ml/model/a_tarball_subdirectory/codetr.pth"
        ]
    elif mode == "yolov13":
        results_data = {
            "name": "Regions of interest",
            "type": "Multiple 2D bounding boxes", 
            "boxes": [],
            "version": {"major": 1, "minor": 0}
        }
        
        json_file_path, results_data  = yolo_detect(video_path)
        return json_file_path, results_data
    else:
        raise ValueError(f"Invalid mode: {mode}")
    
    # result_log = subprocess.run(cmd, capture_output=False, text=False, check=False)
    print(f"[Detection] 실행 명령: {' '.join(cmd)}")
    import time
    start_time = time.time()
    detect_log = subprocess.run(cmd, capture_output=True, text=True, check=False)
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 4분(210초 : 3분30초) 이상이면 yolo_detect로 대체
    if elapsed_time > 240:
        print(f"[ALTER] Detection took {elapsed_time:.2f} seconds (> 240s), switching to yolo_detect")
        json_file_path, results_data = yolo_detect(video_path)
        return json_file_path, results_data

    detect_log_result = None
    if full_frame_mode:
        json_file_path = os.path.join(f"{TEMP_PATH}/{mode}/output", f"{video_path.split('/')[-1].split('.')[0]}_all_frame.json")
    else:
        json_file_path = os.path.join(f"{TEMP_PATH}/{mode}/output", f"{video_path.split('/')[-1].split('.')[0]}_part_frame.json")
    
    return json_file_path, detect_log_result

def random_select_frames_for_glove_classifier(input_video_path, select_frames = 100):
    """랜덤 seek 대신 순차 읽기 + stride 샘플링으로 임시 비디오 생성 시간을 단축"""
    import cv2
    import tempfile

    # 메타 정보 탐색
    cap_probe = cv2.VideoCapture(input_video_path)
    total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap_probe.get(cv2.CAP_PROP_FPS)
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_probe.release()

    target = min(select_frames, total_frames) if total_frames > 0 else 0
    stride = max(1, total_frames // target) if target > 0 else 1
    print(f"[INFO] Frame Sampling for Glove Classifier {target}/{total_frames} (stride={stride})")

    # 임시 비디오 파일 생성
    original_filename = os.path.basename(input_video_path)
    temp_dir = tempfile.mkdtemp()
    temp_video_path = os.path.join(temp_dir, original_filename)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video_path, fourcc, fps if fps and fps > 0 else 25, (width, height))

    # 순차 읽기 후 stride로 샘플링
    cap = cv2.VideoCapture(input_video_path)
    kept = 0
    idx = 0
    while kept < target:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            out.write(frame)
            kept += 1
        idx += 1

    cap.release()
    out.release()
    print(f"[INFO] Random Frame Select for Glove Classifier {min(select_frames, total_frames)}/{total_frames} Frames")
    
    return temp_video_path

def classify_glove_use(video_path, output_dir = f"{TEMP_PATH}/glove_classifer/output", batch_size=4):
    
    random_selected_video_path = random_select_frames_for_glove_classifier(video_path, select_frames = 24)
    
    cmd = [
        "/opt/app/resources/settings/python310/bin/python",
        "/opt/app/resources/godhand/glove_classifer/main.py",
        "--video_path", random_selected_video_path,
        "--output_dir", output_dir,
        "--batch_size", str(batch_size),
        "--model_path", "/opt/ml/model/a_tarball_subdirectory/yolov11s_glove_color_cls.pt"
    ]
    
    print(f"[Glove Classifier] 실행 명령: {' '.join(cmd)}")
    
    # 오프라인 모드 환경 변수를 서브프로세스에 전달
    env = os.environ.copy()
    env.update({
        'YOLO_CONFIG_DIR': '/tmp',
        'ULTRALYTICS_OFFLINE': '1',
        'TORCH_HOME': '/tmp'
    })
    
    classifier_log = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env, timeout=60)
    if classifier_log.returncode != 0:
        print(f"[ERROR] Glove Classifier failed with return code: {classifier_log.returncode}")
        print(f"[ERROR] stdout: {classifier_log.stdout}")
        print(f"[ERROR] stderr: {classifier_log.stderr}")
        return False
    
    # stdout에서 결과 JSON 파싱 시도
    glove_use_result = None
    try:
        # stdout에서 RESULT_JSON: 으로 시작하는 라인 찾기
        for line in classifier_log.stdout.split('\n'):
            if line.startswith('RESULT_JSON:'):
                json_str = line.replace('RESULT_JSON:', '').strip()
                glove_use_result = json.loads(json_str)
                print(f"[INFO] Got results from stdout: {len(glove_use_result)} frames")
                print(f"################### glove_use_result ###################")
                print(glove_use_result)
                print(f"################### glove_use_result ###################")
                
                break
    except Exception as e:
        print(f"[WARNING] Failed to parse results from stdout: {e}")
    
    # stdout에서 결과를 못 받아온 경우 파일에서 읽기 (기존 방식)
    if glove_use_result is None:
        print("Glove Result 반환 못함")
        result_json_path = os.path.join(output_dir, f"{video_path.split('/')[-1].split('.')[0]}.json")
        
        # 결과 파일 존재 여부 확인
        if not os.path.exists(result_json_path):
            print(f"[ERROR] Expected result file not found: {result_json_path}")
            print(f"[ERROR] Glove Classifier may have failed silently")
            print(f"[ERROR] stdout: {classifier_log.stdout}")
            print(f"[ERROR] stderr: {classifier_log.stderr}")
            return False
        
        with open(result_json_path, 'r') as f:
            glove_use_result = json.loads(f.read())
        print(f"[INFO] Got results from file: {len(glove_use_result)} frames")
    
    # 장갑 착용 여부 판단 (0: 장갑 없음, 1: 장갑 있음)
    count_0 = sum(1 for value in glove_use_result.values() if value == "0") # 0 : Glove Use
    count_1 = sum(1 for value in glove_use_result.values() if value == "1") # 1 : Glove Not Use
    glove_use = False if count_1 > count_0 else True  # count_1이 더 크면 장갑 미착용(False), count_0이 더 크면 장갑 착용(True)

    return glove_use
    # return False # for ssddet only

    
    
def byte_tracker(video_path, detection_json_path, output_dir = f"{TEMP_PATH}/ssddet/output"):
    cmd = [
        "/opt/app/resources/settings/python38/bin/python",
        "/opt/app/resources/godhand/ssddet/track.py",
        "--video_path", video_path,
        "--detection_json_path", detection_json_path, # Only Use Full Frame!
        "--output_dir", output_dir
    ]
    
    # 에러 핸들링 개선
    try:
        tracker_result_log = subprocess.run(cmd, capture_output=True, text=True, check=False)
        
        if tracker_result_log.returncode != 0:
            print(f"[ERROR] Tracker failed: {tracker_result_log.stderr}")
            return {"name": "Regions of interest", "type": "Multiple 2D bounding boxes", "boxes": [], "version": {"major": 1, "minor": 0}}

        # stdout에서 결과 JSON 파싱 시도
        tracker_result = None
        try:
            # stdout에서 RESULT_JSON: 으로 시작하는 라인 찾기
            for line in tracker_result_log.stdout.split('\n'):
                if line.startswith('RESULT_JSON:'):
                    json_str = line.replace('RESULT_JSON:', '').strip()
                    tracker_result = json.loads(json_str)
                    print(f"[INFO] Got results from stdout: {len(tracker_result)} frames")
                    print(f"################### tracker_result ###################")
                    if isinstance(tracker_result, dict) and 'boxes' in tracker_result:
                        print({**tracker_result, 'boxes': tracker_result['boxes'][:3]})
                    else:
                        print(tracker_result)
                    print(f"################### tracker_result ###################")
                    
                    break
        except Exception as e:
            print(f"[WARNING] Failed to parse results from stdout: {e}")
        

    except Exception as e:
        print(f"[ERROR] Tracker execution failed: {e}")
        return {"name": "Regions of interest", "type": "Multiple 2D bounding boxes", "boxes": [], "version": {"major": 1, "minor": 0}}
    
    # result_json_path = os.path.join(output_dir, f"{video_path.split('/')[-1].split('.')[0]}_byte_track.json")
    # with open(result_json_path, 'r') as f:
    #     tracker_result = json.loads(f.read())
    return tracker_result

def custom_hand_tracker(video_path):
    """
    Our(GodHand) Logic : 
    [1] Glove Usage Classifier(If Usage Gloves) -> CO-DETR(추천) or SSDDET : Partitial Detection -> SAM2 : Full Detection 
    [2] Glove Usage Classifier(If No Gloves) -> CO-DETR or SSDDET : Full Detection -> Tracker
    """ 
    results_data = {
        "name": "Regions of interest",
        "type": "Multiple 2D bounding boxes", 
        "boxes": [],
        "version": {"major": 1, "minor": 0}
    }
    
    glove_classifer_running_time = None
    det_running_time = None
    seg_running_time = None
    tracker_running_time = None
    
    print(" #### Algorithm Start ####")
    #%%[1 Stage] Glove Classifier 모델 실행
    print(f"\033[48;5;214m\033[37m[Glove Classifier] 실행 시작\033[0m")
    glove_classifer_start_time = time.time()
    glove_use_result = classify_glove_use(video_path, batch_size = 24)
    # glove_use_result = False
    glove_classifer_running_time = time.time()- glove_classifer_start_time# 초 단위 시간 측정
    print(f"\033[48;5;214m\033[37m[Glove Classifier] 실행 완료 및 소요시간: {glove_classifer_running_time:.2f}초")

    # Algorithm Selector : Glove Use 일때만 SAM2 적용
    if glove_use_result:
        full_frame_mode = True
        # print("\033[42m\033[37m[Algorithm 1 Start] Glove Usage Classifier(If Usage Gloves) -> CO-DETR  : Partitial Detection -> SAM2 Tracker : Full Detection\033[0m")
        print("\033[42m\033[37m[Algorithm 1 Start] Glove Usage Classifier(If Usage Gloves) -> YOLOV13  : Full Detection -> BotSort Tracker\033[0m")
        # det_mode = "codetr"
        det_mode = "yolov13"
    else:
        full_frame_mode = True
        print("\033[42m\033[37m[Algorithm 2 Start] Glove Usage Classifier(If No Gloves) -> SSDDET : Full Detection -> Byte Tracker\033[0m")
        det_mode = "ssddet"


    #%%[2 Stage] Hand Tracker 모델 실행
    det_start_time = time.time()
    print(f"\033[48;5;214m\033[37m[Hand Detection Model] 실행 시작\033[0m")
    det_result_json_path, det_log_result = detect_hand_tracker(video_path, det_mode, full_frame_mode)
    det_running_time = time.time() - det_start_time
    print(f"\033[48;5;214m\033[37m[Hand Detection Model] 실행 완료 및 소요시간: {det_running_time:.2f}초\033[0m")
    ## Hand Tracker 결과 형식 예시 det_result_json_path = "/opt/app/resources/godhand/ssddet/output/life-saving-procedure.json" 

    if det_mode == "yolov13":
        results_data = det_log_result
    elif det_mode == "ssddet" and det_result_json_path != None:
        #%%[3-2 Stage] Full- Frame Tracker 모델 실행
        # # Full Tracking
        tracker_start_time = time.time()
        print(f"\033[48;5;214m\033[37m[Tracker] 실행 시작\033[0m")
        results_data = byte_tracker(
            video_path, 
            det_result_json_path, 
            output_dir = f"{TEMP_PATH}/{det_mode}/output")
        tracker_running_time = time.time() - tracker_start_time
        print(f"\033[48;5;214m\033[37m[Tracker] 실행 완료 및 소요시간: {tracker_running_time:.2f}초\033[0m")
    elif det_mode == "ssddet" and det_result_json_path is None and isinstance(det_log_result, dict):
        # SSDDET이 시간 초과로 YOLO로 대체된 경우: YOLO 결과 사용
        results_data = det_log_result

    running_time = {
        "glove_classifer": glove_classifer_running_time if glove_classifer_running_time else 0,
        "det": det_running_time if det_running_time else 0,
        "seg": seg_running_time if seg_running_time else 0,
        "tracker": tracker_running_time if not tracker_running_time else 0
    }
    
    # results_data['boxes'] = []
    # Validate results_data to ensure boxes are not empty
    if not results_data or not results_data.get("boxes"):
        raise ValueError("[ERROR] No hand detection results found. The tracking failed to detect any hands in the video.")
    
    return results_data, running_time


def get_interface_key():
    # The inputs.json is a system generated file that contains information about
    # the inputs that interface with the algorithm
    inputs = load_json_file(
        location=INPUT_PATH / "inputs.json",
    )
    socket_slugs = [sv["interface"]["slug"] for sv in inputs]
    return tuple(sorted(socket_slugs))


def load_json_file(*, location):
    # Reads a json file
    with open(location, "r") as f:
        return json.loads(f.read())


def write_json_file(*, location, content):
    # Writes a json file
    with open(location, "w") as f:
        f.write(json.dumps(content, indent=4))

# Note to the developer:
#   the following function is very generic and should likely
#   be adopted to something more specific for your algorithm/challenge
def load_file(*, location):
    # Reads the content of a file
    with open(location) as f:
        return f.read()


def _show_torch_cuda_info():
    print("=+=" * 10)
    # print("Collecting Torch CUDA information")
    # # print(f"Torch CUDA is available: {(available := torch.cuda.is_available())}")
    # if available:
    #     print(f"\tnumber of devices: {torch.cuda.device_count()}")
    #     # print(f"\tcurrent device: { (current_device := torch.cuda.current_device())}")
    #     print(f"\tproperties: {torch.cuda.get_device_properties(current_device)}")
    # print("=+=" * 10)


if __name__ == "__main__":
    raise SystemExit(run())