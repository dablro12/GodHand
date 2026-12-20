from time import time 
import os
import json
import socket
import urllib.request
import urllib.error

# 완전 오프라인 모드 강제 설정
os.environ.update({
    'ULTRALYTICS_OFFLINE': '1',
    'YOLO_CONFIG_DIR': '/tmp',
    'TORCH_HOME': '/tmp',
    'HF_HUB_OFFLINE': '1',
    'TRANSFORMERS_OFFLINE': '1',
    'HF_DATASETS_OFFLINE': '1',
    'WANDB_MODE': 'offline',
    'WANDB_DISABLED': 'true',
    'COMET_MODE': 'offline',
    'PYTHONPATH': '/opt/app/resources/godhand/settings/python310/lib/python3.10/site-packages',
    'CUDA_VISIBLE_DEVICES': '0'
})

# 모든 네트워크 접속을 차단하는 강력한 가드
def network_guard(*args, **kwargs):
    raise Exception("Network access blocked in Grand Challenge!")

# 모든 네트워크 관련 함수를 차단
socket.socket = network_guard
urllib.request.urlopen = network_guard
urllib.request.Request = network_guard
import argparse
from ultralytics import YOLO 
# BEST_PT = "/opt/app/resources/godhand/results/yolov11s_glove_color_cls.pt"
# BEST_PT = "/opt/ml/model/a_tarball_subdirectory/yolov11s_glove_color_cls.pt"

def main(INPUT_VIDEO_PATH, OUTPUT_DIR, batch_size, BEST_PT = "/opt/ml/model/a_tarball_subdirectory/yolov11s_glove_color_cls.pt"):
    #%% 여기에 코드 작성  
    try:
        # YOLO 모델을 완전 오프라인 모드로 로딩
        print(f"[INFO] Loading YOLO model from: {BEST_PT}")
        model = YOLO(BEST_PT, verbose=False)  # verbose=False로 네트워크 로그 차단
        print(f"[INFO] YOLO model loaded successfully")
    except Exception as e:
        print(f"[ERROR] YOLO 모델 로딩 실패: {e}")
        return None
    
    result_dict = {}
    # GPU 사용 가능 여부 확인
    preds = model.predict(
        source=INPUT_VIDEO_PATH,
        save = False,
        verbose=True,  # 로그 출력 비활성화
        batch=batch_size,
        half=True,
    )
    
    for frame_idx, pred in enumerate(preds):
        probs = pred.probs
        top1 = int(probs.top1)  # glove 0, no_glove 1
        result_dict[f"frame_{frame_idx}"] = str(top1)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, f"{INPUT_VIDEO_PATH.split('/')[-1].split('.')[0]}.json"), "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=4)
    
    # stdout으로도 결과 출력 (subprocess에서 받아올 수 있도록)
    print("RESULT_JSON:", json.dumps(result_dict))
        
    return result_dict

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str)
    parser.add_argument("--output_dir", type=str, default="/opt/app/resources/godhand/glove_classifer/output")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--model_path", type=str, default="/opt/ml/model/a_tarball_subdirectory/yolov11s_glove_color_cls.pt")
    args = parser.parse_args()
    
    print(f"[INFO] Start Glove Usage Classifier")
    start_time = time()
    INPUT_VIDEO_PATH = args.video_path
    OUTPUT_DIR = args.output_dir
    
    results = main(INPUT_VIDEO_PATH, OUTPUT_DIR, args.batch_size, BEST_PT = args.model_path)

    # result exmaple
# {
#     "frame_0": "1",
#     "frame_1": "1",
#     "frame_2": "1",
#     ...
# }
    # print(json.dumps(results))
    # print(f"[INFO] Done")
    # print(f"Time taken: {time() - start_time:.2f} seconds")
    