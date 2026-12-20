# main_all_frame.py (드롭인 교체용)
import os, json, cv2, numpy as np, torch
from threading import Thread
from queue import Queue
from time import time
from mmdet.apis import init_detector, inference_detector

# → CPU 과점유 방지 (GC/컨테이너에서 안정적)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
cv2.setNumThreads(0)
cv2.setUseOptimized(True)

# Enable TF32 where supported (Ampere+), improves throughput with minimal accuracy loss
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
except Exception:
    pass


class ThreadedVideoReader:
    def __init__(self, video_path, queue_size=64):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise IOError(f"Failed to open video: {video_path}")
        # Reduce frame drops by letting backend buffer a few frames (may be backend-specific)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        except Exception:
            pass
        self.queue = Queue(maxsize=queue_size)
        self.stopped = False
        self.index = 0
        self.thread = Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while True:
            if self.stopped:
                break
            ret, frame = self.cap.read()
            if not ret:
                # Sentinel to signal end
                self.queue.put((None, None))
                break
            self.queue.put((self.index, frame))
            self.index += 1

    def read(self):
        return self.queue.get()

    def release(self):
        self.stopped = True
        try:
            self.cap.release()
        except Exception:
            pass

def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h, confidence):
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return [round(cx, 6), round(cy, 6), round(w, 6), round(h, 6), float(confidence)]

def process_single_result(result, frame_shape, result_img_shape=None):
    frame_h, frame_w = frame_shape[:2]
    # If the model ran on a resized image, rescale boxes back to original frame size
    if result_img_shape is not None:
        res_h, res_w = result_img_shape[:2]
        scale_x = res_w / float(frame_w)
        scale_y = res_h / float(frame_h)
    else:
        scale_x = 1.0
        scale_y = 1.0
    out = {}
    for class_id in [0, 1]:
        dets = result[class_id]
        if len(dets) == 0:
            continue
        top = dets[np.argmax(dets[:, 4])]
        x1, y1, x2, y2, conf = top
        # Only keep detections with confidence >= 0.95
        if float(conf) < 0.9:
            continue
        # Map coordinates from resized space back to original frame space if needed
        if scale_x != 1.0 or scale_y != 1.0:
            x1 = x1 / scale_x
            x2 = x2 / scale_x
            y1 = y1 / scale_y
            y2 = y2 / scale_y
        out[str(class_id)] = xyxy_to_yolo(x1, y1, x2, y2, frame_w, frame_h, conf)
    return out

def ssddet_submit_fast(
    video_path, output_dir,
    batch_size=8,
    CONFIG_FILE='/opt/app/resources/godhand/ssddet/configs/COCO/NoiseBox/ENoiseBoxPLUS_r101_fpn_1x_coco.py',
    CHECKPOINT_FILE='/opt/ml/model/a_tarball_subdirectory/ssddet.pth'):
    try:
        print("[INFO] Loading model...")
        model = init_detector(CONFIG_FILE, CHECKPOINT_FILE, device='cuda')
        model.eval()
        # Video frames keep constant shape; allow cuDNN to pick optimal kernels
        torch.backends.cudnn.benchmark = True

        reader = ThreadedVideoReader(video_path, queue_size=max(8, batch_size * 4))

        results = {}
        frames, idxs = [], []
        start = time()

        with torch.inference_mode():
            # Prewarm once with first frame to stabilize kernels/memory
            first_idx, first_frame = reader.read()
            if first_frame is not None:
                try:
                    with torch.cuda.amp.autocast():
                        _ = inference_detector(model, first_frame)
                except Exception:
                    _ = inference_detector(model, first_frame)
                # Also enqueue it for normal processing
                frames.append(first_frame); idxs.append(first_idx)

            while True:
                fid, f = reader.read()
                if f is None:
                    break
                frames.append(f); idxs.append(fid)

                if len(frames) == batch_size:
                    # 가능하면 배치 추론 → 실패하면 1장씩 폴백 (원본 해상도 유지)
                    try:
                        with torch.cuda.amp.autocast():
                            batch_out = inference_detector(model, frames)
                    except Exception:
                        batch_out = [inference_detector(model, im) for im in frames]

                    for im, out, frame_id in zip(frames, batch_out, idxs):
                        results[f"frame_{frame_id}"] = process_single_result(out, im.shape, None)
                    frames.clear(); idxs.clear()

            # 남은 꼬리 처리
            if frames:
                try:
                    with torch.cuda.amp.autocast():
                        batch_out = inference_detector(model, frames)
                except Exception:
                    batch_out = [inference_detector(model, im) for im in frames]
                for im, out, frame_id in zip(frames, batch_out, idxs):
                    results[f"frame_{frame_id}"] = process_single_result(out, im.shape, None)

        reader.release()

        os.makedirs(output_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(video_path))[0]
        outpath = os.path.join(output_dir, f"{base}_all_frame.json")
        with open(outpath, "w") as f:
            json.dump(results, f, indent=2)
        return results

    except Exception as e:
        print(f"[ERROR] {e}")
        return {}

# CLI
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_path", required=True)
    ap.add_argument("--output_dir", default="/opt/app/resources/godhand/ssddet/output")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--model_path", default="/opt/ml/model/a_tarball_subdirectory/ssddet.pth")
    ap.add_argument("--config_file", default="/opt/app/resources/godhand/ssddet/configs/COCO/NoiseBox/ENoiseBoxPLUS_r101_fpn_1x_coco.py")
    args = ap.parse_args()
    
    ssddet_submit_fast(args.video_path, args.output_dir, args.batch_size, args.config_file, args.model_path)
    