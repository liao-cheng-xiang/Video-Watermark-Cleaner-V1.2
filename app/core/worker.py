"""后台工作线程：把耗时的处理/检测放到 QThread，避免界面卡死。

线程 → 界面的通信全部通过 Qt 信号（自动走 QueuedConnection），
不直接操作 UI 对象，也不在子线程里弹窗。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from .detector import Detection, auto_detect
from .pipeline import CancelledError, Pipeline, ProcessOptions


class ProcessWorker(QThread):
    """执行视频处理任务。"""

    #: (百分比, 状态文本)
    progressChanged = Signal(int, str)
    #: 日志行
    logMessage = Signal(str)
    #: 成功，参数为输出文件路径
    finishedOk = Signal(str)
    #: 失败，参数为错误描述
    failed = Signal(str)
    #: 用户取消
    cancelled = Signal()

    def __init__(self, options: ProcessOptions, parent=None):
        super().__init__(parent)
        self.options = options
        self._cancel_requested = False

    def cancel(self) -> None:
        """请求取消（线程安全：只置一个布尔标志）。"""
        self._cancel_requested = True

    # -- QThread ----------------------------------------------------------- #
    def run(self) -> None:  # noqa: D102
        try:
            pipeline = Pipeline(
                self.options,
                log=self.logMessage.emit,
                progress=lambda pct, msg: self.progressChanged.emit(int(pct), msg),
                is_cancelled=lambda: self._cancel_requested,
            )
            output = pipeline.run()
            if self._cancel_requested:
                self.cancelled.emit()
            else:
                self.finishedOk.emit(output)
        except CancelledError:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001 - 统一转成信号，避免线程内异常静默
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class DetectWorker(QThread):
    """执行自动水印检测。"""

    finishedOk = Signal(list)   # list[Detection]
    failed = Signal(str)
    logMessage = Signal(str)

    def __init__(
        self,
        video_path: str,
        *,
        method: str = "temporal",
        start_sec: float = 0.0,
        end_sec: float = -1.0,
        yolo_model: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.video_path = video_path
        self.method = method
        self.start_sec = start_sec
        self.end_sec = end_sec
        self.yolo_model = yolo_model

    def run(self) -> None:  # noqa: D102
        try:
            results: list[Detection] = auto_detect(
                self.video_path,
                method=self.method,
                start_sec=self.start_sec,
                end_sec=self.end_sec,
                yolo_model=self.yolo_model,
                log=self.logMessage.emit,
            )
            self.finishedOk.emit(results)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ProbeWorker(QThread):
    """后台探测视频信息（网络盘/大文件时避免界面卡顿）。"""

    finishedOk = Signal(object)  # ffmpeg_tools.VideoInfo
    failed = Signal(str)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self) -> None:  # noqa: D102
        from . import ffmpeg_tools as ff

        try:
            self.finishedOk.emit(ff.probe(self.path))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def output_exists(path: str) -> bool:
    return Path(path).is_file()


class TrackTestWorker(QThread):
    """在真实视频上试跑运动水印跟踪，报告可靠性。"""

    #: (TrackStats, 最终各区域位置)
    finishedOk = Signal(object, list)
    failed = Signal(str)
    logMessage = Signal(str)

    def __init__(
        self,
        video_path: str,
        regions: list,
        *,
        start_sec: float = 0.0,
        end_sec: float = -1.0,
        max_samples: int = 150,
        track_params: dict | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.video_path = video_path
        self.regions = regions
        self.start_sec = start_sec
        self.end_sec = end_sec
        self.max_samples = max_samples
        self.track_params = dict(track_params or {})

    def run(self) -> None:  # noqa: D102
        from .tracker import preview_track

        try:
            stats, rects = preview_track(
                self.video_path,
                self.regions,
                start_sec=self.start_sec,
                end_sec=self.end_sec,
                max_samples=self.max_samples,
                log=self.logMessage.emit,
                **self.track_params,
            )
            self.finishedOk.emit(stats, rects)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class BatchWorker(QThread):
    """顺序 / 并行执行批量队列。

    跨线程只传不可变的基本类型（index/status/progress/message），
    不把 BatchItem 对象本身丢给界面线程，避免数据竞争。
    """

    #: (index, status, progress, message)
    itemUpdated = Signal(int, str, int, str)
    logMessage = Signal(str)
    finishedOk = Signal(object)   # BatchReport
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self.options = options
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:  # noqa: D102
        from .batch import BatchRunner
        from .pipeline import CancelledError

        try:
            runner = BatchRunner(
                self.options,
                log=self.logMessage.emit,
                on_item=lambda i, item: self.itemUpdated.emit(
                    int(i), str(item.status), int(item.progress), str(item.message)
                ),
                is_cancelled=lambda: self._cancel_requested,
            )
            report = runner.run()
            if self._cancel_requested and report.done == 0:
                self.cancelled.emit()
            else:
                self.finishedOk.emit(report)
        except CancelledError:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ImageProcessWorker(QThread):
    """图片去水印（QThread 只做编排，重型推理仍在 spawn 子进程里）。

    与 ProcessWorker 的区别：输入输出是图片文件，不走 FFmpeg/时间轴/音频。
    但仍然经过 services.scheduler → ProcessTransport → 推理子进程，
    因此"GUI 与重型推理进程隔离"这条铁律同样成立。
    """

    progressChanged = Signal(int, str)
    logMessage = Signal(str)
    finishedOk = Signal(str)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job

    def run(self) -> None:  # noqa: D102
        from pathlib import Path

        try:
            self.progressChanged.emit(5, "加载图片…")
            pipe = self.job["pipeline"]
            src = Path(self.job["input"])
            dst = Path(self.job["output"])
            self.logMessage.emit(f"[图片] {src.name} → {dst.name}")
            self.progressChanged.emit(30, "推理中…")
            res = pipe.run(src, dst)
            self.progressChanged.emit(100, "完成")
            self.logMessage.emit(
                f"[完成] {res.elapsed_s:.2f}s · {res.engine} · 分块 {res.tiles}"
                f" · 遮罩 {res.stats.get('mask_mode', '?')}"
            )
            self.finishedOk.emit(str(res.output))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")
