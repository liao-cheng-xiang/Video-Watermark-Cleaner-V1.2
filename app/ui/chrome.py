"""窗口外框：仿 macOS 的交通灯标题栏 + 圆角窗口。

为什么自己画标题栏
------------------
Windows 原生标题栏的按钮在右侧、带系统图标，和 Apple 的视觉语言完全不同。
这里把主窗口设为无边框，自己画左侧红/黄/绿三个圆点、居中标题，
并把原来窗口内的菜单栏收进右侧的 ⋯ 按钮。

保留的原生能力
--------------
- 拖动标题栏移动窗口；双击标题栏缩放；红黄绿分别对应关闭 / 最小化 / 缩放；
- 窗口四边与四角可拉伸：通过 `nativeEvent` 响应 Windows 的 WM_NCHITTEST，
  返回 HTLEFT / HTRIGHT / ... 交给系统处理（不在纯 Python 里手算 resize）；
- 非 Windows 平台或 nativeEvent 不可用时自动退回普通窗口行为，
  功能不受影响。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QEvent,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

#: 窗口四周留给阴影的透明边距（最大化时为 0）
SHADOW_MARGIN = 10

_CLOSE = "#FF5F57"
_MIN = "#FEBC2E"
_ZOOM = "#28C840"
_INACTIVE = "#D9D9DE"


class TrafficLight(QAbstractButton):
    """macOS 风格的 12px 圆形窗口按钮（悬停显示符号）。"""

    def __init__(self, kind: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.kind = kind
        self._hover_level = 0.0
        self.setFixedSize(12, 12)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._hover_anim = QPropertyAnimation(self, b"hoverLevel", self)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def _get_hover(self) -> float:
        return self._hover_level

    def _set_hover(self, value: float) -> None:
        self._hover_level = float(value)
        self.update()

    hoverLevel = Property(float, _get_hover, _set_hover)

    def _animate_hover(self, target: float, duration: int) -> None:
        try:
            from .motion import animations_enabled

            if not animations_enabled():
                self._hover_level = target
                self.update()
                return
        except Exception:  # noqa: BLE001
            pass
        self._hover_anim.stop()
        self._hover_anim.setDuration(duration)
        self._hover_anim.setStartValue(self._hover_level)
        self._hover_anim.setEndValue(target)
        self._hover_anim.start()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._animate_hover(1.0, 140)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._animate_hover(0.0, 170)
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        active = self.window().isActiveWindow() if self.window() else True
        color = {"close": _CLOSE, "min": _MIN, "zoom": _ZOOM}[self.kind]
        if not active and self._hover_level < 0.2:
            color = _INACTIVE
        painter.setPen(Qt.PenStyle.NoPen)
        # 悬停时圆点轻微放大 0.4px，产生"浮起"的手感
        grow = 0.4 * self._hover_level
        painter.setBrush(QColor(color))
        painter.drawEllipse(QRectF(0.5 - grow, 0.5 - grow, 11.0 + 2 * grow, 11.0 + 2 * grow))

        if self._hover_level > 0.02 and self.isEnabled():
            glyph = QColor(60, 30, 10, int(205 * self._hover_level))
            pen = QPen(glyph, 1.4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            if self.kind == "close":
                painter.drawLine(QPointF(3.7, 3.7), QPointF(8.3, 8.3))
                painter.drawLine(QPointF(8.3, 3.7), QPointF(3.7, 8.3))
            elif self.kind == "min":
                painter.drawLine(QPointF(3.2, 6.0), QPointF(8.8, 6.0))
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(glyph)
                # 两个相对的小三角，近似 macOS 的缩放符号
                painter.drawPolygon(QPolygonF([QPointF(3.0, 7.4), QPointF(3.0, 3.0), QPointF(7.4, 3.0)]))
                painter.drawPolygon(QPolygonF([QPointF(9.0, 4.6), QPointF(9.0, 9.0), QPointF(4.6, 9.0)]))
        painter.end()


class MacTitleBar(QWidget):
    """居中标题 + 左侧交通灯 + 右侧 ⋯ 菜单按钮。"""

    menuRequested = Signal()

    def __init__(self, window: QWidget, parent: QWidget | None = None):
        super().__init__(parent or window)
        self._window = window
        self._drag_offset = None
        self.setObjectName("titleBar")
        self.setFixedHeight(42)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 10, 0)
        layout.setSpacing(0)

        lights = QHBoxLayout()
        lights.setSpacing(8)
        lights.setContentsMargins(0, 0, 0, 0)
        self.btn_close = TrafficLight("close", self)
        self.btn_min = TrafficLight("min", self)
        self.btn_zoom = TrafficLight("zoom", self)
        self.btn_close.clicked.connect(window.close)
        self.btn_min.clicked.connect(window.showMinimized)
        self.btn_zoom.clicked.connect(self._toggle_zoom)
        for b in (self.btn_close, self.btn_min, self.btn_zoom):
            lights.addWidget(b)
        left = QWidget(self)
        left.setFixedWidth(54)
        left.setLayout(lights)

        self.lbl_title = QLabel("", self)
        self.lbl_title.setObjectName("titleLabel")
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        right = QWidget(self)
        right.setFixedWidth(54)
        rl = QHBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addStretch(1)
        self.btn_menu = QPushButton("⋯", right)
        self.btn_menu.setObjectName("chromeMenuButton")
        self.btn_menu.setFixedSize(28, 24)
        self.btn_menu.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_menu.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_menu.setToolTip("菜单")
        self.btn_menu.clicked.connect(self.menuRequested.emit)
        rl.addWidget(self.btn_menu)

        layout.addWidget(left)
        layout.addStretch(1)
        layout.addWidget(self.lbl_title)
        layout.addStretch(1)
        layout.addWidget(right)

    # ---------------------------------------------------------------- #
    def set_title(self, text: str) -> None:
        self.lbl_title.setText(text)

    def set_tooltips(self, close: str, minimize: str, zoom: str, menu: str) -> None:
        self.btn_close.setToolTip(close)
        self.btn_min.setToolTip(minimize)
        self.btn_zoom.setToolTip(zoom)
        self.btn_menu.setToolTip(menu)

    def _toggle_zoom(self) -> None:
        if self._window.isMaximized():
            self._window.showNormal()
        else:
            self._window.showMaximized()

    # ---- 拖动 / 双击缩放 ---- #
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self._window.isMaximized():
            self._drag_offset = event.globalPosition().toPoint() - self._window.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self._window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._toggle_zoom()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class WindowHost(QWidget):
    """透明宿主：四周留出阴影边距，内部放圆角 windowShell。"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("windowHost")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._margin = SHADOW_MARGIN

    def set_margin(self, margin: int) -> None:
        self._margin = margin
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        m = self._margin
        if m <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        shell = QRectF(self.rect()).adjusted(m, m, -m, -m)
        # 由外向内叠加低透明度圆角矩形，形成柔和的系统阴影
        for i in range(m, 0, -1):
            t = 1.0 - (i - 1) / m               # 越靠近窗口越深
            alpha = int(3 + 10 * (t ** 2))
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawRoundedRect(
                shell.adjusted(-i, -i + 2, i, i + 2), 12 + i, 12 + i
            )
        painter.end()


# --------------------------------------------------------------------------- #
# 无边框窗口的四边拉伸（Windows 原生命中测试）
# --------------------------------------------------------------------------- #
HTLEFT = 10
HTRIGHT = 11
HTTOP = 12
HTTOPLEFT = 13
HTTOPRIGHT = 14
HTBOTTOM = 15
HTBOTTOMLEFT = 16
HTBOTTOMRIGHT = 17
WM_NCHITTEST = 0x0084

_EDGE = 9  # 命中区宽度（逻辑像素）


def native_resize_hit_test(widget: QWidget, message) -> int | None:
    """若消息是 WM_NCHITTEST 且落在窗体边缘，返回 HT* 常量；否则 None。"""
    if sys.platform != "win32":
        return None
    try:
        msg = ctypes.wintypes.MSG.from_address(int(message))
        if msg.message != WM_NCHITTEST:
            return None
        x = ctypes.c_short(msg.lParam & 0xFFFF).value
        y = ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
        # 全局坐标 → 窗口本地坐标
        from PySide6.QtCore import QPoint

        local = widget.mapFromGlobal(QPoint(x, y))
        if widget.isMaximized() or widget.isFullScreen():
            return None
        w, h = widget.width(), widget.height()
        m = SHADOW_MARGIN + _EDGE   # 阴影边距也属于可抓取区域
        left = local.x() < m
        right = local.x() >= w - m
        top = local.y() < m
        bottom = local.y() >= h - m
        if left and top:
            return HTTOPLEFT
        if right and top:
            return HTTOPRIGHT
        if left and bottom:
            return HTBOTTOMLEFT
        if right and bottom:
            return HTBOTTOMRIGHT
        if left:
            return HTLEFT
        if right:
            return HTRIGHT
        if top:
            return HTTOP
        if bottom:
            return HTBOTTOM
    except Exception:  # noqa: BLE001 - 任何失败都退回系统默认行为
        return None
    return None
