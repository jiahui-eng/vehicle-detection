"""使用 LBP 或 YOLOX 检测视频中的车辆。原作者 zhanmging。"""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
WINDOW_NAME = "cap"
LBP_MODEL = PROJECT_DIR / "cascade550_1000_25.xml"
YOLOX_MODEL = PROJECT_DIR / "models" / "object_detection_yolox_2022nov.onnx"
VEHICLE_CLASSES = {2: "car", 5: "bus", 7: "truck"}
YOLOX_SIZE = 640


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    label: str = "vehicle"
    score: float | None = None


def load_car_detector(model_path):
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError("当前 OpenCV 缺少 CascadeClassifier，请使用包含该接口的版本。")

    # 先用 Python 读取 XML，避免 OpenCV 在 Windows 上无法打开中文路径。
    model_xml = model_path.read_text(encoding="utf-8-sig")
    flags = cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY
    storage = cv2.FileStorage(model_xml, flags)
    try:
        car_detector = cv2.CascadeClassifier()
        if not storage.isOpened() or not car_detector.read(storage.getFirstTopLevelNode()):
            raise RuntimeError(f"无法加载分类器：{model_path}")
        return car_detector
    finally:
        storage.release()


def infer_lbp(car_detector, frame, scale_factor, min_neighbors):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return [
        Detection(tuple(map(int, box)))
        for box in car_detector.detectMultiScale(gray, scale_factor, min_neighbors)
    ]


def letterbox(frame):
    height, width = frame.shape[:2]
    scale = YOLOX_SIZE / max(height, width)
    resized = cv2.resize(
        frame, (max(1, int(width * scale)), max(1, int(height * scale)))
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    padded = np.full((YOLOX_SIZE, YOLOX_SIZE, 3), 114, dtype=np.float32)
    padded[: rgb.shape[0], : rgb.shape[1]] = rgb
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None]), scale


def unletterbox(box, scale, width, height):
    # OpenCV Zoo pads the right and bottom edges, so the origin stays fixed.
    x, y, w, h = box
    left = max(0, min(width, round(x / scale)))
    top = max(0, min(height, round(y / scale)))
    right = max(0, min(width, round((x + w) / scale)))
    bottom = max(0, min(height, round((y + h) / scale)))
    return left, top, right - left, bottom - top


class YoloXDetector:
    """Decode the raw head outputs of the OpenCV Zoo YOLOX-S export."""

    def __init__(self, model_path, confidence, nms_threshold):
        # Load from memory to support Windows paths with non-ASCII characters.
        model = np.frombuffer(model_path.read_bytes(), dtype=np.uint8)
        self.net = cv2.dnn.readNetFromONNX(model)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.confidence = confidence
        self.nms_threshold = nms_threshold
        # Decode the three feature maps in model output order (strides 8, 16, 32).
        grids, strides = [], []
        for stride in (8, 16, 32):
            size = YOLOX_SIZE // stride
            columns, rows = np.meshgrid(np.arange(size), np.arange(size))
            grids.append(np.column_stack((columns.ravel(), rows.ravel())))
            strides.append(np.full((size * size, 1), stride))
        self.grid = np.concatenate(grids)
        self.strides = np.concatenate(strides)

    def infer(self, frame):
        blob, scale = letterbox(frame)
        self.net.setInput(blob)
        output = self.net.forward()
        if output.shape != (1, len(self.grid), 85):
            raise ValueError(f"YOLOX-S 输出维度不匹配：{output.shape}")

        rows = output[0]
        classes = rows[:, 5:].argmax(axis=1)
        scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + classes]
        eligible = (scores > self.confidence) & np.isin(classes, tuple(VEHICLE_CLASSES))
        if not eligible.any():
            return []
        with np.errstate(over="ignore", invalid="ignore"):
            sizes = np.exp(rows[eligible, 2:4]) * self.strides[eligible]
            centers = (rows[eligible, :2] + self.grid[eligible]) * self.strides[eligible]
        boxes = np.hstack((centers - sizes / 2, sizes))
        valid = np.isfinite(boxes).all(axis=1) & (sizes > 0).all(axis=1)
        boxes, scores, classes = boxes[valid], scores[eligible][valid], classes[eligible][valid]
        if not len(boxes):
            return []
        # All three categories are evaluated as vehicles. Suppress duplicate boxes
        # for the same vehicle even if the model was uncertain about its category.
        kept = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores.tolist(), self.confidence, self.nms_threshold
        )
        height, width = frame.shape[:2]
        detections = []
        for index in kept:
            box = unletterbox(boxes[index], scale, width, height)
            if box[2] > 0 and box[3] > 0:
                detections.append(
                    Detection(box, VEHICLE_CLASSES[int(classes[index])], float(scores[index]))
                )
        return detections


def draw_status(frame, detector_name, frames_shown, box_count, fps, inference_ms):
    height, width = frame.shape[:2]
    fps_text = f"{fps:.1f}" if fps is not None else "--"
    lines = (
        (f"DETECTING | {detector_name.upper()}", (110, 235, 150)),
        (f"Frame {frames_shown} | Boxes {box_count}", (245, 245, 245)),
        (f"FPS {fps_text} | Infer {inference_ms:.0f} ms", (245, 245, 245)),
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(height / 720, width / 900)
    thickness = max(1, round(scale * 2))
    padding = max(1, round(scale * 12))
    text_size, baseline = cv2.getTextSize("Ag", font, scale, thickness)
    line_height = text_size[1] + baseline + padding
    text_width = max(cv2.getTextSize(text, font, scale, thickness)[0][0] for text, _ in lines)
    cv2.rectangle(
        frame, (padding, padding), (text_width + 3 * padding, 3 * line_height + 2 * padding),
        (24, 28, 32), cv2.FILLED,
    )
    for row, (text, color) in enumerate(lines):
        origin = (2 * padding, 2 * padding + text_size[1] + row * line_height)
        cv2.putText(frame, text, origin, font, scale, color, thickness, cv2.LINE_AA)


def play_video(infer, video_path, detector_name="vehicle"):
    capture = cv2.VideoCapture(str(video_path))
    window_opened = False
    frames_shown = 0
    display_times = deque(maxlen=31)
    end_reason = "视频读取结束"
    try:
        if not capture.isOpened():
            raise RuntimeError(f"无法打开视频：{video_path}")

        while True:
            ok, frame = capture.read()
            if not ok:
                if not frames_shown:
                    raise RuntimeError(f"无法读取视频首帧：{video_path}")
                break

            inference_started = perf_counter()
            detections = infer(frame)
            inference_ms = (perf_counter() - inference_started) * 1000
            for detection in detections:
                x, y, w, h = detection.box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                if detection.score is not None:
                    cv2.putText(
                        frame, f"{detection.label} {detection.score:.2f}", (x, max(16, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA,
                    )

            frames_shown += 1
            display_times.append(perf_counter())
            interval = display_times[-1] - display_times[0]
            fps = (len(display_times) - 1) / interval if interval > 0 else None
            draw_status(frame, detector_name, frames_shown, len(detections), fps, inference_ms)
            cv2.imshow(WINDOW_NAME, frame)
            window_opened = True
            if cv2.waitKey(1000 // 12) & 0xFF == ord("q"):
                end_reason = "按 q 退出"
                break
    finally:
        capture.release()
        if window_opened:
            cv2.destroyWindow(WINDOW_NAME)
    print(f"{end_reason}，共显示 {frames_shown} 帧。")


def detect_cars(car_detector, video_path, scale_factor, min_neighbors):
    """原有 LBP 视频入口。"""
    infer = partial(infer_lbp, car_detector, scale_factor=scale_factor, min_neighbors=min_neighbors)
    play_video(infer, video_path, "lbp")


def add_detector_arguments(parser):
    parser.add_argument("--detector", choices=("lbp", "yolox"), default="lbp")
    parser.add_argument(
        "--model", type=Path, help="LBP XML 或 OpenCV Zoo YOLOX-S ONNX 模型文件",
    )
    parser.add_argument("--scale-factor", type=float, default=1.3, help="LBP 搜索尺度倍率")
    parser.add_argument("--min-neighbors", type=int, default=5, help="LBP 最小邻居数")
    parser.add_argument("--confidence", type=float, default=0.35, help="YOLOX 置信度阈值")
    parser.add_argument("--nms-threshold", type=float, default=0.5, help="YOLOX 去重 IoU 阈值")


def build_detector(args):
    if args.detector == "lbp":
        if not math.isfinite(args.scale_factor) or args.scale_factor <= 1:
            raise ValueError("--scale-factor 必须是大于 1 的有限数值")
        if args.min_neighbors < 0:
            raise ValueError("--min-neighbors 不能小于 0")
        model_path = args.model or LBP_MODEL
        classifier = load_car_detector(model_path)
        return partial(
            infer_lbp, classifier, scale_factor=args.scale_factor, min_neighbors=args.min_neighbors
        ), model_path

    if not 0 <= args.confidence <= 1 or not 0 <= args.nms_threshold <= 1:
        raise ValueError("--confidence 和 --nms-threshold 必须在 0 到 1 之间")
    model_path = args.model or YOLOX_MODEL
    detector = YoloXDetector(model_path, args.confidence, args.nms_threshold)
    return detector.infer, model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_detector_arguments(parser)
    parser.add_argument("--video", type=Path, default=PROJECT_DIR / "video" / "1.mp4")
    args = parser.parse_args()

    try:
        infer, _ = build_detector(args)
        play_video(infer, args.video, args.detector)
    except ValueError as error:
        parser.error(str(error))
    except (OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"车辆检测失败：{error}\n")


if __name__ == "__main__":
    main()
