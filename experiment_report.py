"""记录一次视频检测的实际统计，并将报告保存在项目目录。"""

from collections import Counter
from datetime import datetime
from os import getpid
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock


REPORT_PATTERN = "评估报告_*.txt"
VEHICLE_NAMES = {"vehicle": "车辆", "car": "汽车", "bus": "公交车", "truck": "卡车"}


class ExperimentReport:
    def __init__(self, directory, video_path, config):
        self.video_path = video_path
        self.config = config
        self.started_at = datetime.now().astimezone()
        self.finished_at = None
        self.path = directory / f"评估报告_{self.started_at:%Y%m%d_%H%M%S_%f}_{getpid()}.txt"
        self.status = "加载模型"
        self.detail = ""
        self._statistics_lock = Lock()
        self._frames = 0
        self._total_frames = 0
        self._last_boxes = 0
        self._peak_boxes = 0
        self._frames_with_boxes = 0
        self._resolution = "—"
        self._inference_ms = 0.0
        self._processing_ms = 0.0
        self._classes = Counter()
        self._saved_text = None

    def record_frame(self, detections, total_frames, width, height, inference_ms, processing_ms):
        with self._statistics_lock:
            self._frames += 1
            self._total_frames = total_frames
            self._last_boxes = len(detections)
            self._peak_boxes = max(self._peak_boxes, self._last_boxes)
            self._frames_with_boxes += bool(detections)
            self._resolution = f"{width} × {height}"
            self._inference_ms += inference_ms
            self._processing_ms += processing_ms
            self._classes.update(detection.label for detection in detections)

    def finish(self, status, detail=""):
        self.status, self.detail = status, detail
        self.finished_at = datetime.now().astimezone()

    def render(self):
        with self._statistics_lock:
            frames, total = self._frames, self._total_frames
            classes = sorted(self._classes.items())
            boxes = sum(self._classes.values())
            lines = [
                "车辆检测实验评估报告",
                "",
                f"视频文件  {self.video_path.name}",
                f"视频路径  {self.video_path}",
                f"运行状态  {self.status}",
                f"开始时间  {self.started_at:%Y-%m-%d %H:%M:%S %z}",
                f"结束时间  {self.finished_at.strftime('%Y-%m-%d %H:%M:%S %z') if self.finished_at else '—'}",
                f"检测器    {self.config.detector.upper()}",
                f"视频分辨率  {self._resolution}",
                "",
                f"已处理帧数  {f'{frames} / {total}' if total else frames}",
                f"检出车辆的帧数  {self._frames_with_boxes}",
                f"最近一帧检测框数  {self._last_boxes if frames else '—'}",
                f"单帧峰值框数  {self._peak_boxes if frames else '—'}",
                f"累计检测框次  {boxes}",
                f"平均每帧框数  {f'{boxes / frames:.2f}' if frames else '—'}",
                f"平均检测耗时  {f'{self._inference_ms / frames:.2f} ms' if frames else '—'}",
                f"平均帧处理速度  {f'{1000 * frames / self._processing_ms:.2f} FPS' if self._processing_ms else '—'}",
                "",
                "车型框次",
                *([f"{VEHICLE_NAMES.get(label, label)}  {count}" for label, count in classes] or ["—"]),
            ]

        if self.config.detector == "lbp":
            parameters = f"尺度倍率 {self.config.scale_factor:g}，最小邻居数 {self.config.min_neighbors}"
        else:
            parameters = f"置信度 {self.config.confidence:g}，NMS IoU {self.config.nms_threshold:g}"
        lines += [
            "",
            f"检测参数  {parameters}",
            "框次按逐帧检测结果累加。同一车辆在不同帧中可重复出现。",
            "平均帧处理速度包含读帧、检测和预览图像准备，暂停和界面显示时间单独处理。",
            "精确率和召回率由带人工标注的离线评估提供。",
        ]
        if self.detail:
            lines += ["", f"备注  {self.detail}"]
        return "\n".join(lines) + "\n"

    def save(self, text):
        if text == self._saved_text and self.path.is_file():
            return
        temporary = NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent, delete=False
        )
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                temporary.write(text)
            temporary_path.replace(self.path)
        finally:
            temporary_path.unlink(missing_ok=True)
        self._saved_text = text
