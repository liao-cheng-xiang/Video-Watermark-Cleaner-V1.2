"""视频预览画布：显示画面 + 鼠标框选/移动/缩放水印区域。

坐标系统有两种，务必区分清楚：
- 控件坐标（widget）：鼠标事件直接给出的坐标，随窗口大小变化；
- 视频坐标（video）：视频原始像素坐标，**导出时用的就是这套**。
两者通过 _disp（画面在控件中的实际显示矩形）与 _scale 互相映射。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QMenu, QWidget

from . import i18n, motion

#: 手柄大小（控件像素）
HANDLE_SIZE = 7
#: 新框最小尺寸（视频像素）
MIN_REGION_SIZE = 6


class VideoCanvas(QWidget):
    """带框选能力的画面显示控件。"""

    regionAdded = Signal(object)      # (x, y, w, h) 视频坐标
    regionChanged = Signal()          # 区域被移动/缩放/删除，需要刷新列表
    selectionChanged = Signal(int)    # 当前选中索引，-1 表示无

    # 交互状态
    _IDLE, _CREATE, _MOVE, _RESIZE = range(4)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(QSize(480, 300))
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAcceptDrops(False)
        self.setContextMenuPolicy(Qt.DefaultContextMenu)

        self._image: QImage | None = None
        self._pixmap: QPixmap | None = None
        self._disp = QRect()          # 画面在控件中的显示矩形
        self._scale = 1.0
        self._regions: list[QRect] = []   # 视频坐标
        self._selected = -1

        self._mode = self._IDLE
        self._drag_start = QPoint()
        self._drag_cur = QPoint()
        self._orig_rect = QRect()
        self._resize_handle = ""

        # 动效状态
        self._pulse_index = -1
        self._pulse_value = 1.0
        self._pulse_anim: QPropertyAnimation | None = None
        self._frame_reveal = 1.0
        self._reveal_anim: QPropertyAnimation | None = None

    # ------------------------------------------------------------------ #
    # 动效属性（QPropertyAnimation 驱动）
    # ------------------------------------------------------------------ #
    def _get_region_pulse(self) -> float:
        return self._pulse_value

    def _set_region_pulse(self, value: float) -> None:
        self._pulse_value = float(value)
        self.update()

    regionPulse = Property(float, _get_region_pulse, _set_region_pulse)

    def _get_frame_reveal(self) -> float:
        return self._frame_reveal

    def _set_frame_reveal(self, value: float) -> None:
        self._frame_reveal = float(value)
        self.update()

    frameReveal = Property(float, _get_frame_reveal, _set_frame_reveal)

    def _animate_region(self, index: int) -> None:
        """新建/选中区域时：外圈高亮由扩散到收拢（约 360ms）。"""
        if not motion.animations_enabled() or not (0 <= index < len(self._regions)):
            self._pulse_index = -1
            self._pulse_value = 1.0
            return
        self._pulse_index = index
        self._pulse_value = 0.0
        if self._pulse_anim is None:
            self._pulse_anim = QPropertyAnimation(self, b"regionPulse", self)
            self._pulse_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._pulse_anim.stop()
        self._pulse_anim.setDuration(360)
        self._pulse_anim.setStartValue(0.0)
        self._pulse_anim.setEndValue(1.0)
        self._pulse_anim.start()

    # ------------------------------------------------------------------ #
    # 数据接口
    # ------------------------------------------------------------------ #
    def set_drop_highlight(self, on: bool) -> None:
        """拖拽悬停时高亮投放框，给出"可以放这里"的即时反馈。"""
        if getattr(self, "_drop_highlight", False) != bool(on):
            self._drop_highlight = bool(on)
            self.update()

    def set_frame(self, rgb: np.ndarray | None) -> None:
        """设置当前显示的画面（RGB ndarray）。"""
        had_frame = self._pixmap is not None
        if rgb is None:
            self._image = None
            self._pixmap = None
        else:
            h, w = rgb.shape[:2]
            self._image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(self._image)
        self._recalc_display()
        if self._pixmap is None:
            self._frame_reveal = 1.0
        elif not had_frame and motion.animations_enabled():
            # 首次出图：从暗到亮淡入（约 300ms），后续视频帧不再动画
            self._frame_reveal = 0.0
            if self._reveal_anim is None:
                self._reveal_anim = QPropertyAnimation(self, b"frameReveal", self)
                self._reveal_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._reveal_anim.stop()
            self._reveal_anim.setDuration(300)
            self._reveal_anim.setStartValue(0.0)
            self._reveal_anim.setEndValue(1.0)
            self._reveal_anim.start()
        self.update()

    def clear_frame(self) -> None:
        self.set_frame(None)

    def set_regions(self, regions: list[tuple[int, int, int, int]]) -> None:
        old_count = len(self._regions)
        self._regions = [QRect(int(x), int(y), int(w), int(h)) for x, y, w, h in regions]
        if self._selected >= len(self._regions):
            self._selected = -1
        if len(self._regions) > old_count and self._regions:
            self._animate_region(len(self._regions) - 1)
        self.update()

    def regions(self) -> list[tuple[int, int, int, int]]:
        return [(r.x(), r.y(), r.width(), r.height()) for r in self._regions]

    def set_selected(self, index: int) -> None:
        new_index = index if 0 <= index < len(self._regions) else -1
        if new_index != self._selected and new_index >= 0:
            self._animate_region(new_index)
        self._selected = new_index
        self.update()

    def selected_index(self) -> int:
        return self._selected

    def remove_selected(self) -> None:
        if 0 <= self._selected < len(self._regions):
            self._regions.pop(self._selected)
            self._selected = min(self._selected, len(self._regions) - 1)
            self.regionChanged.emit()
            self.update()

    def clear_regions(self) -> None:
        self._regions.clear()
        self._selected = -1
        self.regionChanged.emit()
        self.update()

    # ------------------------------------------------------------------ #
    # 坐标换算
    # ------------------------------------------------------------------ #
    def _recalc_display(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            self._disp = QRect()
            self._scale = 1.0
            return
        fw, fh = self._pixmap.width(), self._pixmap.height()
        cw, ch = max(1, self.width()), max(1, self.height())
        self._scale = min(cw / fw, ch / fh)
        dw, dh = int(fw * self._scale), int(fh * self._scale)
        self._disp = QRect((cw - dw) // 2, (ch - dh) // 2, dw, dh)

    def _to_video_point(self, p: QPoint) -> QPoint:
        if self._scale <= 0 or self._disp.isNull():
            return QPoint(0, 0)
        vx = int(round((p.x() - self._disp.x()) / self._scale))
        vy = int(round((p.y() - self._disp.y()) / self._scale))
        return QPoint(vx, vy)

    def _to_widget_rect(self, r: QRect) -> QRect:
        if self._scale <= 0:
            return QRect()
        return QRect(
            self._disp.x() + int(r.x() * self._scale),
            self._disp.y() + int(r.y() * self._scale),
            max(1, int(r.width() * self._scale)),
            max(1, int(r.height() * self._scale)),
        )

    def _clamp_video_rect(self, r: QRect) -> QRect:
        if self._image is None:
            return r
        fw, fh = self._image.width(), self._image.height()
        x1 = max(0, min(fw, r.x()))
        y1 = max(0, min(fh, r.y()))
        x2 = max(0, min(fw, r.x() + r.width()))
        y2 = max(0, min(fh, r.y() + r.height()))
        return QRect(x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    # ------------------------------------------------------------------ #
    # 命中测试
    # ------------------------------------------------------------------ #
    def _hit_handle(self, widget_pos: QPoint, rect: QRect) -> str:
        """判断鼠标是否落在某个手柄上。"""
        wr = self._to_widget_rect(rect)
        h = HANDLE_SIZE
        x, y, w, ht = wr.x(), wr.y(), wr.width(), wr.height()
        points = {
            "tl": QRect(x - h // 2, y - h // 2, h, h),
            "tr": QRect(x + w - h // 2, y - h // 2, h, h),
            "bl": QRect(x - h // 2, y + ht - h // 2, h, h),
            "br": QRect(x + w - h // 2, y + ht - h // 2, h, h),
            "tm": QRect(x + w // 2 - h // 2, y - h // 2, h, h),
            "bm": QRect(x + w // 2 - h // 2, y + ht - h // 2, h, h),
            "lm": QRect(x - h // 2, y + ht // 2 - h // 2, h, h),
            "rm": QRect(x + w - h // 2, y + ht // 2 - h // 2, h, h),
        }
        for name, rect_w in points.items():
            if rect_w.contains(widget_pos):
                return name
        return ""

    def _region_at(self, widget_pos: QPoint) -> int:
        for i in range(len(self._regions) - 1, -1, -1):
            if self._to_widget_rect(self._regions[i]).contains(widget_pos):
                return i
        return -1

    # ------------------------------------------------------------------ #
    # 鼠标 / 键盘
    # ------------------------------------------------------------------ #
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._image is None or event.button() != Qt.LeftButton:
            return
        pos = event.position().toPoint()
        if not self._disp.contains(pos):
            return
        self.setFocus()

        # 1) 优先命中已选中区域的手柄
        if 0 <= self._selected < len(self._regions):
            handle = self._hit_handle(pos, self._regions[self._selected])
            if handle:
                self._mode = self._RESIZE
                self._resize_handle = handle
                self._drag_start = pos
                self._orig_rect = QRect(self._regions[self._selected])
                return

        # 2) 命中区域本体 → 选中并准备移动
        hit = self._region_at(pos)
        if hit >= 0:
            self._selected = hit
            self.selectionChanged.emit(hit)
            self._mode = self._MOVE
            self._drag_start = pos
            self._orig_rect = QRect(self._regions[hit])
            self.update()
            return

        # 3) 空白处 → 新建选区
        self._mode = self._CREATE
        self._drag_start = pos
        self._drag_cur = pos
        self._selected = -1
        self.selectionChanged.emit(-1)
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._image is None:
            return
        pos = event.position().toPoint()

        if self._mode == self._IDLE:
            self._update_cursor(pos)
            return

        self._drag_cur = pos
        if self._mode == self._MOVE and 0 <= self._selected < len(self._regions):
            delta = self._to_video_point(pos) - self._to_video_point(self._drag_start)
            moved = QRect(self._orig_rect)
            moved.translate(delta)
            self._regions[self._selected] = self._clamp_video_rect(moved)
        elif self._mode == self._RESIZE and 0 <= self._selected < len(self._regions):
            self._regions[self._selected] = self._clamp_video_rect(
                self._resized_rect(self._orig_rect, self._resize_handle, pos)
            )
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.LeftButton or self._mode == self._IDLE:
            return
        pos = event.position().toPoint()

        if self._mode == self._CREATE:
            rect = QRect(self._drag_start, pos).normalized()
            video_rect = self._rect_widget_to_video(rect)
            video_rect = self._clamp_video_rect(video_rect)
            if video_rect.width() >= MIN_REGION_SIZE and video_rect.height() >= MIN_REGION_SIZE:
                self._regions.append(video_rect)
                self._selected = len(self._regions) - 1
                self._animate_region(self._selected)
                self.regionAdded.emit(
                    (video_rect.x(), video_rect.y(), video_rect.width(), video_rect.height())
                )
                self.selectionChanged.emit(self._selected)
        elif self._mode in (self._MOVE, self._RESIZE):
            self.regionChanged.emit()

        self._mode = self._IDLE
        self._resize_handle = ""
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            self.remove_selected()
        elif key == Qt.Key_Escape:
            self._mode = self._IDLE
            self.set_selected(-1)
        elif key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down) and self._selected >= 0:
            step = 10 if event.modifiers() & Qt.ShiftModifier else 1
            dx = -step if key == Qt.Key_Left else (step if key == Qt.Key_Right else 0)
            dy = -step if key == Qt.Key_Up else (step if key == Qt.Key_Down else 0)
            r = self._regions[self._selected]
            self._regions[self._selected] = self._clamp_video_rect(r.translated(dx, dy))
            self.regionChanged.emit()
            self.update()
        else:
            super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        if self._image is None:
            return
        pos = event.pos()
        hit = self._region_at(pos)
        menu = QMenu(self)
        act_del = menu.addAction(i18n.tr("删除该区域"))
        act_del.setEnabled(hit >= 0)
        act_clear = menu.addAction(i18n.tr("清空所有区域"))
        act_clear.setEnabled(bool(self._regions))
        chosen = menu.exec(event.globalPos())
        if chosen == act_del and hit >= 0:
            self._selected = hit
            self.remove_selected()
        elif chosen == act_clear:
            self.clear_regions()

    # ------------------------------------------------------------------ #
    def _resized_rect(self, orig: QRect, handle: str, cur_widget: QPoint) -> QRect:
        """根据拖拽手柄计算新的视频坐标矩形。"""
        cur_video = self._to_video_point(cur_widget)
        r = QRect(orig)
        left, top = r.x(), r.y()
        right, bottom = r.x() + r.width(), r.y() + r.height()
        if "l" in handle:
            left = cur_video.x()
        if "r" in handle:
            right = cur_video.x()
        if "t" in handle:
            top = cur_video.y()
        if "b" in handle:
            bottom = cur_video.y()
        return QRect(QPoint(left, top), QPoint(right, bottom)).normalized()

    def _rect_widget_to_video(self, rect: QRect) -> QRect:
        p1 = self._to_video_point(rect.topLeft())
        p2 = self._to_video_point(rect.bottomRight())
        return QRect(p1, p2).normalized()

    def _update_cursor(self, pos: QPoint) -> None:
        if 0 <= self._selected < len(self._regions):
            handle = self._hit_handle(pos, self._regions[self._selected])
            cursors = {
                "tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor,
                "tr": Qt.SizeBDiagCursor, "bl": Qt.SizeBDiagCursor,
                "tm": Qt.SizeVerCursor, "bm": Qt.SizeVerCursor,
                "lm": Qt.SizeHorCursor, "rm": Qt.SizeHorCursor,
            }
            if handle:
                self.setCursor(cursors.get(handle, Qt.ArrowCursor))
                return
        if self._region_at(pos) >= 0:
            self.setCursor(Qt.SizeAllCursor)
        elif self._disp.contains(pos):
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    # ------------------------------------------------------------------ #
    # 绘制
    # ------------------------------------------------------------------ #
    def resizeEvent(self, event) -> None:  # noqa: N802
        self._recalc_display()
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # 圆角深色画布（macOS 深色内容区的观感）
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 14, 14)
        painter.setClipPath(clip)
        painter.fillRect(self.rect(), QColor("#141416"))

        if self._pixmap is None or self._pixmap.isNull():
            # 空状态：画一个虚线投放框，让"可以拖进来"这件事一眼可见
            highlight = getattr(self, "_drop_highlight", False)
            box = self.rect().adjusted(40, 40, -40, -40)
            pen = QPen(QColor(10, 132, 255) if highlight else QColor(84, 84, 88))
            pen.setWidthF(1.5)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(10, 132, 255, 18) if highlight else Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box, 16, 16)

            painter.setPen(QColor(255, 255, 255) if highlight else QColor(235, 235, 245))
            font = QFont()
            font.setPixelSize(19)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.drawText(
                box.adjusted(0, 0, 0, -74), Qt.AlignCenter,
                i18n.tr("把视频或图片直接拖到这里" if not highlight else "松手即可载入"),
            )

            font2 = QFont()
            font2.setPixelSize(12)
            painter.setFont(font2)
            painter.setPen(QColor(152, 152, 157))
            painter.drawText(
                box.adjusted(0, 74, 0, 0), Qt.AlignCenter,
                i18n.tr(
                    "或者点右侧的「打开视频 / 打开图片」\n"
                    "视频：MP4 / MOV / AVI / MKV / WEBM\n"
                    "图片：PNG / JPG / WEBP / BMP / TIFF\n"
                    "载入后在画面上按住左键拖动即可框选水印区域"
                ),
            )
            painter.end()
            return

        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        if self._frame_reveal < 0.999:
            painter.setOpacity(max(0.0, self._frame_reveal))
        painter.drawPixmap(self._disp, self._pixmap)
        painter.setOpacity(1.0)

        # 已有区域
        for i, r in enumerate(self._regions):
            wr = self._to_widget_rect(r)
            selected = i == self._selected
            color = QColor(255, 159, 10) if selected else QColor(48, 209, 88)

            # 新建/选中的区域：外圈高亮向外扩散并淡出（约 360ms）
            if i == self._pulse_index and self._pulse_value < 0.999:
                p = self._pulse_value
                grow = (1.0 - p) * 10.0
                glow = QColor(color)
                glow.setAlpha(int(140 * (1.0 - p)))
                painter.setPen(QPen(glow, 2.0 + 6.0 * (1.0 - p)))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    QRectF(wr).adjusted(-grow, -grow, grow, grow), 4 + grow, 4 + grow
                )

            pen = QPen(color, 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(wr)

            # 半透明填充，方便看清覆盖范围
            fill = QColor(color)
            fill.setAlpha(40)
            painter.fillRect(wr, fill)

            # 序号标签（圆角小胶囊）
            label = f"#{i + 1}"
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            metrics = painter.fontMetrics()
            tw = metrics.horizontalAdvance(label) + 12
            th = metrics.height() + 4
            lx = wr.x()
            ly = max(0, wr.y() - th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(lx, ly, tw, th), th / 2, th / 2)
            painter.setPen(QColor(20, 20, 22))
            painter.drawText(QRect(lx, ly, tw, th), Qt.AlignCenter, label)

            # 选中时画白色圆形手柄
            if selected:
                painter.setPen(QPen(QColor(255, 255, 255), 1.5))
                painter.setBrush(color)
                for cx, cy in self._handle_points(wr):
                    rr = HANDLE_SIZE / 2
                    painter.drawEllipse(QPointF(cx, cy), rr, rr)
                painter.setBrush(Qt.BrushStyle.NoBrush)

        # 正在拖拽的新选区
        if self._mode == self._CREATE:
            rect = QRect(self._drag_start, self._drag_cur).normalized()
            pen = QPen(QColor(255, 69, 58), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            painter.setPen(QColor(255, 255, 255))
            painter.setFont(QFont("Segoe UI", 9))
            fw = self._image.width() if self._image else 0
            fh = self._image.height() if self._image else 0
            info = (
                f"{max(0, int(rect.width() / self._scale))}×{max(0, int(rect.height() / self._scale))}"
                f"  @({max(0, int((rect.x() - self._disp.x()) / self._scale))},"
                f"{max(0, int((rect.y() - self._disp.y()) / self._scale))})"
                f"  {i18n.tr('画面 %d×%d' % (fw, fh))}"
            )
            painter.drawText(rect.x(), max(12, rect.y() - 4), info)

        painter.end()

    @staticmethod
    def _handle_points(r: QRect) -> list[tuple[int, int]]:
        x, y, w, h = r.x(), r.y(), r.width(), r.height()
        return [
            (x, y), (x + w // 2, y), (x + w, y),
            (x, y + h // 2), (x + w, y + h // 2),
            (x, y + h), (x + w // 2, y + h), (x + w, y + h),
        ]
