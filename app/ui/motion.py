"""轻量、可关闭的界面动效（Apple / macOS 风格）。

全部用 `QPropertyAnimation` + `OutCubic`，时长在 80~360ms 之间：
- 窗口首次显示：整体淡入；
- 任意按钮按下：轻微变暗（按下反馈），松开回弹；
- 进度条：数值平滑过渡，不跳变；
- 右侧设置面板：滚轮平滑滚动，而不是一格一格瞬移；
- 标题栏 ⋯ 菜单 / 语言子菜单：淡入；
- 模式徽标：换文案时淡入切换；
- 画布：首次出图淡入，新建/选中水印区域时出现一圈扩散高亮。

测试与截图可以设置环境变量 `VWC_DISABLE_ANIMATIONS=1` 关闭全部动效
（此时所有控件退化为即时更新，不影响任何功能）。
"""

from __future__ import annotations

import os

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QEvent,
    QObject,
    QPropertyAnimation,
    Qt,
)
from PySide6.QtWidgets import (
    QGraphicsOpacityEffect,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QWidget,
)

DUR_FAST = 120
DUR_MED = 220
DUR_SLOW = 320


def animations_enabled() -> bool:
    """是否启用动画；测试/截图可用 VWC_DISABLE_ANIMATIONS=1 关闭。"""
    return os.environ.get("VWC_DISABLE_ANIMATIONS", "").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    )


def _new_anim(target, prop: bytes, duration: int, parent=None) -> QPropertyAnimation:
    anim = QPropertyAnimation(target, prop, parent or target)
    anim.setDuration(duration)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    return anim


def fade_in_window(widget: QWidget, duration: int = DUR_SLOW) -> QPropertyAnimation | None:
    """窗口淡入（windowOpacity 0 → 1）。"""
    if not animations_enabled():
        return None
    try:
        widget.setWindowOpacity(0.0)
    except Exception:  # noqa: BLE001 - 平台不支持透明度时直接放弃动画
        return None
    anim = _new_anim(widget, b"windowOpacity", duration, widget)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.start()
    return anim


class FadeLabel(QLabel):
    """文案变化时淡入的 QLabel（用于模式徽标等偶尔变化的标签）。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fx = QGraphicsOpacityEffect(self)
        self._fx.setOpacity(1.0)
        self.setGraphicsEffect(self._fx)
        self._fade = _new_anim(self._fx, b"opacity", DUR_MED, self)

    def setText(self, text: str) -> None:  # noqa: N802
        changed = text != self.text()
        super().setText(text)
        if changed and animations_enabled() and self.isVisible():
            self._fade.stop()
            self._fx.setOpacity(0.25)
            self._fade.setDuration(DUR_MED)
            self._fade.setStartValue(0.25)
            self._fade.setEndValue(1.0)
            self._fade.start()


class FadeMenu(QMenu):
    """弹出时淡入的菜单（macOS 菜单的柔和出现感）。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fade: QPropertyAnimation | None = None

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if animations_enabled():
            try:
                self.setWindowOpacity(0.0)
            except Exception:  # noqa: BLE001
                return
            self._fade = _new_anim(self, b"windowOpacity", 150, self)
            self._fade.setStartValue(0.0)
            self._fade.setEndValue(1.0)
            self._fade.start()


class AnimatedProgressBar(QProgressBar):
    """数值变化时平滑过渡的进度条（缓出）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._anim = _new_anim(self, b"animatedValue", DUR_MED + 80, self)

    def _get_animated(self) -> float:
        return float(self.value())

    def _set_animated(self, value: float) -> None:
        super().setValue(int(round(value)))

    animatedValue = Property(float, _get_animated, _set_animated)

    def setValue(self, value: int) -> None:  # noqa: N802
        value = int(value)
        if (
            not animations_enabled()
            or not self.isVisible()
            or value == self.value()
        ):
            self._anim.stop()
            super().setValue(value)
            return
        self._anim.stop()
        self._anim.setDuration(DUR_MED + 80)
        self._anim.setStartValue(float(self.value()))
        self._anim.setEndValue(float(value))
        self._anim.start()


class SmoothScrollArea(QScrollArea):
    """滚轮平滑滚动的 QScrollArea（缓出，约 2~3 帧惯性）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        bar = self.verticalScrollBar()
        self._scroll_anim = _new_anim(bar, b"value", 200, self)
        self._scroll_target = 0

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not animations_enabled():
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        pixel = event.pixelDelta().y() if hasattr(event, "pixelDelta") else 0
        if delta == 0 and pixel == 0:
            super().wheelEvent(event)
            return
        bar = self.verticalScrollBar()
        running = self._scroll_anim.state() == QPropertyAnimation.State.Running
        base = self._scroll_target if running else bar.value()
        if delta:
            step = -int(delta / 120.0 * 110)
        else:
            step = -int(pixel * 1.6)
        target = max(bar.minimum(), min(bar.maximum(), base + step))
        self._scroll_target = target
        self._scroll_anim.stop()
        self._scroll_anim.setDuration(190)
        self._scroll_anim.setStartValue(bar.value())
        self._scroll_anim.setEndValue(target)
        self._scroll_anim.start()
        event.accept()


class PressFeedbackFilter(QObject):
    """全局按钮按压反馈：按下轻微变暗（~80ms），松开恢复（~160ms）。"""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if isinstance(obj, QPushButton) and animations_enabled():
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._animate(obj, 0.72, 90)
            elif et == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._animate(obj, 1.0, 170)
            elif et == QEvent.Type.Leave:
                self._animate(obj, 1.0, 170)
        return super().eventFilter(obj, event)

    @staticmethod
    def _animate(button: QPushButton, target: float, duration: int) -> None:
        fx = button.graphicsEffect()
        if not isinstance(fx, QGraphicsOpacityEffect):
            fx = QGraphicsOpacityEffect(button)
            fx.setOpacity(1.0)
            button.setGraphicsEffect(fx)
        anim = getattr(button, "_press_feedback_anim", None)
        if anim is None or anim.targetObject() is not fx:
            anim = _new_anim(fx, b"opacity", duration, button)
            button._press_feedback_anim = anim
        anim.stop()
        anim.setDuration(duration)
        anim.setStartValue(fx.opacity())
        anim.setEndValue(target)
        anim.start()


def install(app) -> None:
    """给 QApplication 安装动效（幂等）。"""
    if app is None or getattr(app, "_motion_installed", False):
        return
    app._press_feedback = PressFeedbackFilter(app)
    app.installEventFilter(app._press_feedback)
    app._motion_installed = True


__all__ = [
    "AnimatedProgressBar",
    "FadeLabel",
    "FadeMenu",
    "PressFeedbackFilter",
    "SmoothScrollArea",
    "animations_enabled",
    "fade_in_window",
    "install",
]
