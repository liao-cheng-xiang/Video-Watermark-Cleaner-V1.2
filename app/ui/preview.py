"""视频预览控制器：基于 OpenCV 的取帧 / 跳转 / 播放。

为什么不用 QMediaPlayer？
- QMediaPlayer 需要额外的 Qt Multimedia 后端（打包体积更大，Windows 上还依赖系统解码器）；
- 而我们本来就要用 OpenCV 逐帧处理，直接用同一套解码路径预览，所见即所得，
  框选坐标与处理坐标天然一致（不会出现"预览带旋转、处理不带旋转"的错位问题）。

代价：预览没有声音。导出时音频会原样保留。
如需带声预览，可额外接入 QMediaPlayer 做“音频轨”，见 README「进阶」章节。
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal


def bgr_to_rgb_array(frame: np.ndarray) -> np.ndarray:
    """BGR -> RGB 连续数组（QImage 需要连续内存）。"""
    return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


class FrameGrabber:
    """封装 cv2.VideoCapture 的随机取帧。"""

    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频：{path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if self.fps <= 0 or self.fps != self.fps:  # 处理 NaN
            self.fps = 25.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.duration = self.frame_count / self.fps if self.frame_count > 0 else 0.0
        self._last_index = -1

    # -- 基本操作 ---------------------------------------------------------- #
    def seek_frame(self, index: int) -> np.ndarray | None:
        """跳到指定帧并返回画面（BGR）。"""
        if self.frame_count > 0:
            index = max(0, min(self.frame_count - 1, int(index)))
        else:
            index = max(0, int(index))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            # 某些容器 seek 会失败，退化为从头顺序读取
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return None
        self._last_index = index
        return frame

    def seek_sec(self, seconds: float) -> np.ndarray | None:
        return self.seek_frame(int(round(max(0.0, seconds) * self.fps)))

    def read_next(self) -> np.ndarray | None:
        """顺序读取下一帧（播放用）。"""
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        self._last_index += 1
        return frame

    def current_index(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:  # noqa: BLE001
            pass


class PreviewController(QObject):
    """给界面用的取帧接口（统一转成 RGB ndarray）。"""

    frameReady = Signal(object, int)   # (rgb ndarray, frame_index)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._grabber: FrameGrabber | None = None
        self.current_index = 0

    # -- 生命周期 ---------------------------------------------------------- #
    def open(self, path: str) -> None:
        self.close()
        self._grabber = FrameGrabber(path)
        self.current_index = 0

    def close(self) -> None:
        if self._grabber is not None:
            self._grabber.release()
            self._grabber = None

    @property
    def is_open(self) -> bool:
        return self._grabber is not None

    # -- 属性 -------------------------------------------------------------- #
    @property
    def fps(self) -> float:
        return self._grabber.fps if self._grabber else 25.0

    @property
    def frame_count(self) -> int:
        return self._grabber.frame_count if self._grabber else 0

    @property
    def duration(self) -> float:
        return self._grabber.duration if self._grabber else 0.0

    @property
    def size(self) -> tuple[int, int]:
        if not self._grabber:
            return (0, 0)
        return (self._grabber.width, self._grabber.height)

    # -- 取帧 -------------------------------------------------------------- #
    def frame_at(self, index: int) -> np.ndarray | None:
        if not self._grabber:
            return None
        frame = self._grabber.seek_frame(index)
        if frame is None:
            return None
        self.current_index = index
        return bgr_to_rgb_array(frame)

    def frame_at_sec(self, seconds: float) -> np.ndarray | None:
        if not self._grabber:
            return None
        return self.frame_at(int(round(max(0.0, seconds) * self.fps)))

    def next_frame(self) -> np.ndarray | None:
        if not self._grabber:
            return None
        frame = self._grabber.read_next()
        if frame is None:
            return None
        self.current_index += 1
        return bgr_to_rgb_array(frame)

    def index_to_sec(self, index: int) -> float:
        return index / self.fps if self.fps > 0 else 0.0
