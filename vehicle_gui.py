"""基于 PyQt6 的本地视频车辆检测窗口。"""

from __future__ import annotations

import math
import sys
from argparse import Namespace
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Lock
from time import perf_counter

import cv2
from PyQt6.QtCore import QObject, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFontDatabase, QImage, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSizePolicy, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from experiment_report import ExperimentReport, REPORT_PATTERN, VEHICLE_NAMES
from regizeCar import PROJECT_DIR, Detection, build_detector


STATES = {
    "idle": ("待机", "#475569", "#edf1f6"),
    "ready": ("就绪", "#155e75", "#e6f3f7"),
    "loading": ("加载模型", "#155e75", "#e6f3f7"),
    "running": ("检测中", "#11604c", "#e2f4eb"),
    "pausing": ("暂停中", "#854306", "#fff2d8"),
    "paused": ("已暂停", "#854306", "#fff2d8"),
    "stopping": ("停止中", "#854306", "#fff2d8"),
    "stopped": ("已停止", "#475569", "#edf1f6"),
    "completed": ("已完成", "#11604c", "#e2f4eb"),
    "error": ("出错", "#9c2525", "#feeaea"),
}


@dataclass(frozen=True)
class FrameSnapshot:
    image: QImage
    detections: tuple[Detection, ...]
    frame_number: int
    total_frames: int
    inference_ms: float


class LatestFrame:
    """工作线程只保留最新帧，界面读取后清空。"""

    def __init__(self):
        self._lock = Lock()
        self._frame = None

    def put(self, frame):
        with self._lock:
            self._frame = frame

    def take(self):
        with self._lock:
            frame = self._frame
            self._frame = None
            return frame


class PlaybackControl:
    def __init__(self):
        self._condition = Condition()
        self._paused = False
        self._stopped = False

    def pause(self):
        with self._condition:
            self._paused = True

    def resume(self):
        with self._condition:
            self._paused = False
            self._condition.notify_all()

    def stop(self):
        with self._condition:
            self._stopped = True
            self._condition.notify_all()

    def wait_for_next_frame(self, on_paused):
        with self._condition:
            if self._paused and not self._stopped:
                on_paused()
            self._condition.wait_for(lambda: self._stopped or not self._paused)
            return not self._stopped


class DetectionWorker(QObject):
    ready = pyqtSignal()
    paused = pyqtSignal()
    finished = pyqtSignal(str, str)

    def __init__(self, video_path, config, control, latest_frame, experiment):
        super().__init__()
        self.video_path = video_path
        self.config = config
        self.control = control
        self.latest_frame = latest_frame
        self.experiment = experiment

    @pyqtSlot()
    def run(self):
        status, detail = "stopped", ""
        capture = None
        try:
            infer, _ = build_detector(self.config)
            if self.control.wait_for_next_frame(self.paused.emit):
                capture = cv2.VideoCapture(str(self.video_path))
                if not capture.isOpened():
                    raise RuntimeError(f"无法打开视频 {self.video_path.name}")
                total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                total_frames = int(total) if math.isfinite(total) and total > 0 else 0
                self.ready.emit()
                frame_number = 0
                while self.control.wait_for_next_frame(self.paused.emit):
                    frame_started = perf_counter()
                    ok, frame = capture.read()
                    if not ok:
                        if not frame_number:
                            raise RuntimeError(f"无法读取首帧 {self.video_path.name}")
                        if total_frames > frame_number:
                            raise RuntimeError(f"视频提前读完，已处理 {frame_number} / {total_frames} 帧")
                        status = "completed"
                        break

                    start = perf_counter()
                    detections = tuple(infer(frame))
                    inference_ms = (perf_counter() - start) * 1000
                    height, width = frame.shape[:2]
                    image = QImage(
                        frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888
                    ).copy()
                    frame_number += 1
                    self.experiment.record_frame(
                        detections, total_frames, width, height, inference_ms,
                        (perf_counter() - frame_started) * 1000,
                    )
                    self.latest_frame.put(
                        FrameSnapshot(image, detections, frame_number, total_frames, inference_ms)
                    )
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            status, detail = "error", str(error)
        finally:
            if capture is not None:
                capture.release()
            self.finished.emit(status, detail)


class VideoPreview(QWidget):
    frame_presented = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.snapshot = None
        self._last_painted = 0

    def minimumSizeHint(self):
        return QSize(400, 300)

    def reset(self):
        self._last_painted = 0
        self.snapshot = None
        self.update()

    def set_snapshot(self, snapshot):
        self.snapshot = snapshot
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101820"))
        snapshot = self.snapshot
        if snapshot is None:
            painter.setPen(QColor("#aab8c2"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开视频后，点击开始检测")
            painter.end()
            return

        image = snapshot.image
        scale = min(self.width() / image.width(), self.height() / image.height())
        width, height = image.width() * scale, image.height() * scale
        left, top = (self.width() - width) / 2, (self.height() - height) / 2
        target = QRectF(left, top, width, height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, image)
        painter.setClipRect(target)
        box_color = QColor("#4eeab7")
        painter.setPen(QPen(box_color, 2))
        labels = []
        for detection in snapshot.detections:
            x, y, box_width, box_height = detection.box
            rectangle = QRectF(
                left + x * scale, top + y * scale, box_width * scale, box_height * scale
            )
            painter.drawRect(rectangle)
            if detection.score is not None:
                name = VEHICLE_NAMES.get(detection.label, detection.label)
                labels.append((rectangle, f"{name} {detection.score:.0%}"))

        metrics = painter.fontMetrics()
        drawn_labels = []
        painter.setPen(QColor("#10372e"))
        for rectangle, label in labels:
            label_width = metrics.horizontalAdvance(label) + 10
            label_height = metrics.height() + 4
            label_left = min(rectangle.left(), max(left, target.right() - label_width))
            label_top = max(top, rectangle.top() - label_height)
            label_rect = QRectF(label_left, label_top, label_width, label_height)
            if not any(label_rect.intersects(other) for other in drawn_labels):
                painter.fillRect(label_rect, box_color)
                painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)
                drawn_labels.append(label_rect)
        painter.end()
        if snapshot.frame_number != self._last_painted:
            self._last_painted = snapshot.frame_number
            self.frame_presented.emit(snapshot)


STYLE = """
QWidget#shell { background: #edf1f5; color: #18252f; }
QWidget { font-family: "Microsoft YaHei UI", "Segoe UI"; font-size: 13px; }
QLabel#title { font-size: 27px; font-weight: 700; color: #14242d; }
QLabel#fileName, QLabel#metricLabel, QLabel#progressText { color: #526371; }
QLabel#section { font-size: 15px; font-weight: 700; color: #182b34; }
QFrame#card, QFrame#toolbar { background: white; border: 1px solid #dbe4e9; border-radius: 9px; }
QLabel#metricValue { font-size: 21px; font-weight: 700; color: #172d37; }
QLabel#message { color: #8b3731; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
    background: white; border: 1px solid #cad7df; border-radius: 6px; padding: 6px 11px;
    color: #193341; min-height: 24px;
}
QPushButton:hover { background: #edf5f6; }
QPushButton#primary { background: #126956; color: white; border-color: #126956; font-weight: 700; }
QPushButton#primary:hover { background: #0d5747; }
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QPushButton#primary:disabled {
    background: #edf1f4; border-color: #e0e7eb; color: #677884;
}
QProgressBar { background: #d9e4ea; border: none; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #16816a; border-radius: 3px; }
"""


class DetectorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.video_path = None
        self._thread = None
        self._worker = None
        self._control = None
        self._latest_frame = LatestFrame()
        self._presented_times = deque(maxlen=31)
        self._closing = False
        self._report_dialog = None
        self._experiment = None
        self.setWindowTitle("车辆检测")
        self.resize(1280, 800)
        self.setMinimumSize(880, 610)
        self._build_ui()
        self._set_state("idle")
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(16)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._report_timer = QTimer(self)
        self._report_timer.setInterval(1000)
        self._report_timer.timeout.connect(self._sync_experiment_report)

    def _build_ui(self):
        shell = QWidget()
        shell.setObjectName("shell")
        shell.setStyleSheet(STYLE)
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(12)
        self.setCentralWidget(shell)

        title = QLabel("车辆检测")
        title.setObjectName("title")
        layout.addWidget(title)

        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        tools = QHBoxLayout(toolbar)
        tools.setContentsMargins(12, 8, 12, 8)
        self.open_button = QPushButton("打开视频")
        self.open_button.clicked.connect(self._choose_video)
        tools.addWidget(self.open_button)
        self.file_name = QLabel("未选择视频")
        self.file_name.setObjectName("fileName")
        self.file_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tools.addWidget(self.file_name, 1)
        tools.addWidget(QLabel("检测器"))
        self.detector = QComboBox()
        self.detector.addItem("YOLOX", "yolox")
        self.detector.addItem("LBP", "lbp")
        tools.addWidget(self.detector)
        self.start_button = QPushButton("开始")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        self.pause_button = QPushButton("暂停")
        self.pause_button.clicked.connect(self.pause_or_resume)
        self.stop_button = QPushButton("停止")
        self.stop_button.clicked.connect(self.stop)
        for button in (self.start_button, self.pause_button, self.stop_button):
            tools.addWidget(button)
        layout.addWidget(toolbar)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.preview = VideoPreview()
        self.preview.frame_presented.connect(self._on_frame_presented)
        body.addWidget(self.preview, 1)
        body.addWidget(self._build_sidebar())
        layout.addLayout(body, 1)

        self.progress_text = QLabel("已处理 0 帧")
        self.progress_text.setObjectName("progressText")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        layout.addWidget(self.progress_text)
        layout.addWidget(self.progress)

    def _build_sidebar(self):
        sidebar = QFrame()
        sidebar.setObjectName("card")
        sidebar.setFixedWidth(305)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(17, 15, 17, 15)
        layout.setSpacing(14)

        heading = QLabel("运行状态")
        heading.setObjectName("section")
        layout.addWidget(heading)
        self.status = QLabel()
        layout.addWidget(self.status, alignment=Qt.AlignmentFlag.AlignLeft)

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(14)
        metrics.setVerticalSpacing(13)
        self.metrics = {}
        for index, label in enumerate(("当前帧框数", "已处理帧", "显示 FPS", "检测耗时")):
            block = QVBoxLayout()
            block.setSpacing(2)
            title = QLabel(label)
            title.setObjectName("metricLabel")
            value = QLabel("—")
            value.setObjectName("metricValue")
            block.addWidget(title)
            block.addWidget(value)
            metrics.addLayout(block, index // 2, index % 2)
            self.metrics[label] = value
        layout.addLayout(metrics)
        heading = QLabel("模型参数")
        heading.setObjectName("section")
        layout.addWidget(heading)
        self.settings = QStackedWidget()
        yolo_panel = QWidget()
        yolo_form = QFormLayout(yolo_panel)
        yolo_form.setContentsMargins(0, 0, 0, 0)
        self.confidence = QDoubleSpinBox()
        self.nms = QDoubleSpinBox()
        for field, default in ((self.confidence, 0.35), (self.nms, 0.50)):
            field.setRange(0, 1)
            field.setSingleStep(0.05)
            field.setValue(default)
        yolo_form.addRow("置信度", self.confidence)
        yolo_form.addRow("NMS 阈值", self.nms)
        self.settings.addWidget(yolo_panel)
        lbp_panel = QWidget()
        lbp_form = QFormLayout(lbp_panel)
        lbp_form.setContentsMargins(0, 0, 0, 0)
        self.scale_factor = QDoubleSpinBox()
        self.scale_factor.setRange(1.01, 3.0)
        self.scale_factor.setSingleStep(0.05)
        self.scale_factor.setValue(1.3)
        self.min_neighbors = QSpinBox()
        self.min_neighbors.setRange(0, 100)
        self.min_neighbors.setValue(5)
        lbp_form.addRow("尺度倍率", self.scale_factor)
        lbp_form.addRow("最小邻居数", self.min_neighbors)
        self.settings.addWidget(lbp_panel)
        self.detector.currentIndexChanged.connect(self.settings.setCurrentIndex)
        layout.addWidget(self.settings)

        self.message = QLabel()
        self.message.setObjectName("message")
        self.message.setWordWrap(True)
        self.message.hide()
        layout.addWidget(self.message)
        layout.addStretch()
        self.report_button = QPushButton("打开评估报告")
        self.report_button.clicked.connect(self._open_report)
        layout.addWidget(self.report_button)
        return sidebar

    def _set_state(self, state, detail=""):
        self.state = state
        title, color, background = STATES[state]
        self.status.setText(title)
        self.status.setStyleSheet(
            f"color: {color}; background: {background}; padding: 4px 10px;"
            "border-radius: 5px; font-weight: 700;"
        )
        self.message.setText(detail)
        self.message.setVisible(bool(detail))
        active = self._thread is not None
        self.open_button.setEnabled(not active)
        self.detector.setEnabled(not active)
        self.settings.setEnabled(not active)
        self.start_button.setEnabled(not active and self.video_path is not None)
        self.pause_button.setEnabled(state in {"running", "paused"})
        self.pause_button.setText("继续" if state == "paused" else "暂停")
        self.stop_button.setEnabled(active and state != "stopping")
        if state != "running":
            self._presented_times.clear()
            self.metrics["显示 FPS"].setText("—")
        if active:
            self._experiment.status, self._experiment.detail = title, detail
            self._sync_experiment_report()

    def _reset_preview(self):
        self._latest_frame.take()
        self.preview.reset()
        self._presented_times.clear()
        for label in self.metrics.values():
            label.setText("—")
        self.progress.setValue(0)
        self.progress.hide()
        self.progress_text.setText("已处理 0 帧")

    def _choose_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开视频",
            str(self.video_path.parent if self.video_path else PROJECT_DIR / "video"),
            "视频文件 (*.mp4 *.avi *.mkv *.mov *.m4v *.wmv);;所有文件 (*)",
        )
        if path:
            self.select_video(Path(path))

    def select_video(self, path):
        if self._thread is not None:
            return
        if not path.is_file():
            self._set_state("error", f"找不到视频 {path.name}")
            return
        self.video_path = path
        self._experiment = None
        self.file_name.setText(path.name)
        self.file_name.setToolTip(str(path))
        self._reset_preview()
        self._set_state("ready")

    def start(self):
        if self.video_path is None or self._thread is not None:
            return
        config = Namespace(
            detector=self.detector.currentData(), model=None, confidence=self.confidence.value(),
            nms_threshold=self.nms.value(), scale_factor=self.scale_factor.value(),
            min_neighbors=self.min_neighbors.value(),
        )
        self._reset_preview()
        self._control = PlaybackControl()
        self._experiment = ExperimentReport(PROJECT_DIR, self.video_path, config)
        self._thread = QThread(self)
        self._worker = DetectionWorker(
            self.video_path, config, self._control, self._latest_frame, self._experiment
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.ready.connect(self._on_ready)
        self._worker.paused.connect(self._on_paused)
        self._worker.finished.connect(self._on_worker_finished)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._set_state("loading")
        self._preview_timer.start()
        self._report_timer.start()
        self._thread.start()

    def pause_or_resume(self):
        if self.state == "running":
            self._control.pause()
            self._set_state("pausing")
        elif self.state == "paused":
            self._set_state("running")
            self._control.resume()

    def stop(self):
        if self._control is not None:
            self._control.stop()
            self._set_state("stopping")

    @pyqtSlot()
    def _on_ready(self):
        if self.state == "loading":
            self._set_state("running")

    @pyqtSlot()
    def _on_paused(self):
        if self.state == "pausing":
            self._refresh_preview()
            self._set_state("paused")

    @pyqtSlot(str, str)
    def _on_worker_finished(self, state, detail):
        self._outcome = ("stopped", "") if self.state == "stopping" else (state, detail)
        self._thread.quit()

    @pyqtSlot()
    def _on_thread_finished(self):
        self._preview_timer.stop()
        self._report_timer.stop()
        self._refresh_preview()
        self._thread = None
        self._worker = None
        self._control = None
        state, detail = self._outcome
        self._experiment.finish(STATES[state][0], detail)
        self._set_state(state, detail)
        self._sync_experiment_report()
        if self._closing:
            self.close()

    def _refresh_preview(self):
        snapshot = self._latest_frame.take()
        if snapshot is not None:
            self.preview.set_snapshot(snapshot)

    @pyqtSlot(object)
    def _on_frame_presented(self, snapshot):
        self.metrics["当前帧框数"].setText(str(len(snapshot.detections)))
        self.metrics["已处理帧"].setText(str(snapshot.frame_number))
        self.metrics["检测耗时"].setText(f"{snapshot.inference_ms:.0f} ms")
        if self.state == "running":
            self._presented_times.append(perf_counter())
            interval = self._presented_times[-1] - self._presented_times[0]
            if interval > 0:
                fps = (len(self._presented_times) - 1) / interval
                self.metrics["显示 FPS"].setText(f"{fps:.1f}")
        if snapshot.total_frames and snapshot.frame_number <= snapshot.total_frames:
            self.progress.setValue(round(1000 * snapshot.frame_number / snapshot.total_frames))
            self.progress.show()
            self.progress_text.setText(f"已处理 {snapshot.frame_number} / {snapshot.total_frames} 帧")
        else:
            self.progress.hide()
            self.progress_text.setText(f"已处理 {snapshot.frame_number} 帧")

    def _sync_experiment_report(self):
        experiment = self._experiment
        if experiment is None:
            return ""
        report = experiment.render()
        try:
            experiment.save(report)
        except OSError as error:
            self.message.setText(f"评估报告保存失败：{error}")
            self.message.show()
        if self._report_dialog is not None and self._report_dialog.isVisible():
            self._show_report_text(experiment.path, report)
        return report

    def _open_report(self):
        path = self._experiment.path if self._experiment is not None else max(
            PROJECT_DIR.glob(REPORT_PATTERN), key=lambda entry: entry.name, default=None
        )
        try:
            if self._experiment is not None:
                report = self._sync_experiment_report()
            elif path is not None:
                report = path.read_text(encoding="utf-8-sig")
            else:
                report = "开始检测后，这里将显示本次实验的统计数据。"
        except (OSError, UnicodeError) as error:
            QMessageBox.warning(self, "无法打开评估报告", f"{path.name}\n{error}")
            return

        if self._report_dialog is None:
            self._report_dialog = QDialog(self)
            self._report_dialog.setWindowTitle("评估报告")
            self._report_dialog.resize(860, 640)
            layout = QVBoxLayout(self._report_dialog)
            self._report_filename = QLabel()
            self._report_filename.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(self._report_filename)
            self._report_text = QPlainTextEdit()
            self._report_text.setReadOnly(True)
            self._report_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self._report_text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
            layout.addWidget(self._report_text)
            close_button = QPushButton("关闭")
            close_button.clicked.connect(self._report_dialog.close)
            layout.addWidget(close_button, alignment=Qt.AlignmentFlag.AlignRight)

        self._show_report_text(path, report)
        self._report_dialog.show()
        self._report_dialog.raise_()
        self._report_dialog.activateWindow()

    def _show_report_text(self, path, report):
        self._report_filename.setText(f"项目目录  {path.name}" if path else "")
        self._report_filename.setToolTip(str(path) if path else "")
        if self._report_text.toPlainText() != report:
            vertical = self._report_text.verticalScrollBar()
            horizontal = self._report_text.horizontalScrollBar()
            top, left = vertical.value(), horizontal.value()
            self._report_text.setPlainText(report)
            vertical.setValue(top)
            horizontal.setValue(left)

    def closeEvent(self, event):
        if self._thread is not None:
            event.ignore()
            self._closing = True
            self.stop()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("车辆检测")
    window = DetectorWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
