"""在已标注的视频帧上评估车辆检测，输出逐帧 JSON。"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from regizeCar import PROJECT_DIR, add_detector_arguments, build_detector


BASELINE = PROJECT_DIR / "vehicle-evaluation" / "results.json"
BASELINE_FILES = {BASELINE, BASELINE.with_name("report.txt"), BASELINE.with_name("examples.png")}
IOU_THRESHOLD = 0.5


def in_scope(box, video, width, height):
    x, y, w, h = box
    return w >= 64 and h >= 64 and y + h / 2 >= 0.35 * height and (
        video != "1.mp4" or x + w / 2 >= 0.125 * width
    )


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_h = max(0, min(ay + ah, by + bh) - max(ay, by))
    overlap = overlap_w * overlap_h
    return overlap / (aw * ah + bw * bh - overlap)


def match_boxes(labels, predictions, threshold=IOU_THRESHOLD):
    if not labels or not predictions:
        return []
    scores = np.array([[iou(label, prediction) for prediction in predictions] for label in labels])
    # Each additional valid match outweighs the total IoU of any assignment.
    weights = np.where(scores >= threshold, scores + min(scores.shape) + 1, 0)
    labels_idx, predictions_idx = linear_sum_assignment(weights, maximize=True)
    return [
        {"ground_truth_index": int(row), "prediction_index": int(col), "iou": round(scores[row, col], 4)}
        for row, col in zip(labels_idx, predictions_idx)
        if weights[row, col] > 0
    ]


def metrics(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def summarize(frames):
    return metrics(*(sum(frame["metrics"][name] for frame in frames) for name in ("tp", "fp", "fn")))


def evaluate(infer, annotations, video_dir):
    grouped = defaultdict(list)
    for annotation in annotations:
        grouped[annotation["video"]].append(annotation)
    if not grouped:
        raise ValueError("没有可评估的标注帧")

    frames = []
    warmed_up = False
    for video, entries in grouped.items():
        capture = cv2.VideoCapture(str(video_dir / video))
        try:
            if not capture.isOpened():
                raise ValueError(f"无法打开评估视频：{video_dir / video}")
            for entry in entries:
                frame_index = entry["frame"]
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, image = capture.read()
                if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame_index + 1:
                    raise ValueError(f"无法读取指定视频帧：{video} 第 {frame_index} 帧")
                height, width = image.shape[:2]
                if (width, height) != (entry["width"], entry["height"]):
                    raise ValueError(f"视频尺寸与标注不一致：{video} 第 {frame_index} 帧")
                if not warmed_up:
                    infer(image)
                    warmed_up = True
                started = perf_counter()
                detections = infer(image)
                elapsed_ms = (perf_counter() - started) * 1000

                labels = [box for box in entry["ground_truth"] if in_scope(box, video, width, height)]
                predictions, ignored = [], []
                for detection in detections:
                    group = predictions if in_scope(detection.box, video, width, height) else ignored
                    group.append(detection)
                matches = match_boxes(labels, [detection.box for detection in predictions])
                tp = len(matches)
                frames.append({
                    "video": video,
                    "frame": frame_index,
                    "time_seconds": entry["time_seconds"],
                    "width": width,
                    "height": height,
                    "ground_truth": labels,
                    "predictions": [asdict(detection) for detection in predictions],
                    "ignored_predictions": [asdict(detection) for detection in ignored],
                    "matches": matches,
                    "metrics": metrics(tp, len(predictions) - tp, len(labels) - tp),
                    "inference_ms": round(elapsed_ms, 3),
                })
        finally:
            capture.release()

    return {
        "overall": summarize(frames),
        "by_video": {
            video: summarize([frame for frame in frames if frame["video"] == video])
            for video in grouped
        },
        "inference_ms": {
            "p50": round(float(np.percentile([frame["inference_ms"] for frame in frames], 50)), 3),
            "p95": round(float(np.percentile([frame["inference_ms"] for frame in frames], 95)), 3),
        },
        "frames": frames,
    }


def evaluate_configuration(args):
    source = json.loads(args.annotations.read_text(encoding="utf-8"))
    annotations = source["frames"]
    if args.only_video:
        missing = set(args.only_video) - {entry["video"] for entry in annotations}
        if missing:
            raise ValueError(f"以下视频没有标注：{', '.join(sorted(missing))}")
    entries = [
        entry for entry in annotations if not args.only_video or entry["video"] in args.only_video
    ]
    infer, model_path = build_detector(args)
    result = evaluate(infer, entries, args.video_dir)
    parameters = (
        {"scale_factor": args.scale_factor, "min_neighbors": args.min_neighbors}
        if args.detector == "lbp"
        else {"confidence": args.confidence, "nms_threshold": args.nms_threshold}
    )
    return {
        "method": {
            "detector": args.detector,
            "model": model_path.name,
            "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
            "annotations": args.annotations.name,
            "parameters": parameters,
            "iou_threshold": IOU_THRESHOLD,
            "scope": source["method"]["scope"],
            "opencv_version": cv2.__version__,
            "timing": "单次预热后计时，含预处理、推理、后处理，解码与显示单独处理。",
        },
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_detector_arguments(parser)
    parser.add_argument("--annotations", type=Path, default=BASELINE)
    parser.add_argument("--video-dir", type=Path, default=PROJECT_DIR / "video")
    parser.add_argument("--only-video", action="append", help="限指定视频文件名，可重复")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {*BASELINE_FILES, args.annotations.resolve()}:
        parser.error("--output 必须使用独立的结果文件，原始评估材料受保护")
    try:
        result = evaluate_configuration(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, KeyError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"评估失败：{error}\n")
    print(json.dumps(result["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
