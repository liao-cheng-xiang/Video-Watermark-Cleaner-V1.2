"""主窗口：视频导入、预览、框选、参数设置、任务执行与日志。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
from PySide6.QtCore import QEvent, QPoint, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QDesktopServices,
    QGuiApplication,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    APP_ID,
    APP_NAME_CN,
    APP_VERSION,
    ENCODER_CHOICES,
    ORG_NAME,
    SUPPORTED_VIDEO_EXTS,
    default_output_path,
    default_output_root,
    find_model,
    is_dir_writable,
    writable_output_dir,
    is_supported_video,
    models_dir,
    suggested_output_dir,
)
from . import i18n, motion, theme
from .chrome import SHADOW_MARGIN, MacTitleBar, WindowHost, native_resize_hit_test
from .motion import AnimatedProgressBar, FadeLabel, FadeMenu, SmoothScrollArea
from ..core import ffmpeg_tools as ff
from ..core.ffmpeg_tools import FFmpegError, VideoInfo, format_hms
from ..core.inpainter import INPAINT_MODES, create_inpainter, gpu_report
from ..core.mask import build_mask, build_shape_mask
from ..core.pipeline import ProcessOptions
from ..core.worker import (
    DetectWorker,
    ImageProcessWorker,
    ProcessWorker,
    TrackTestWorker,
)
from ..utils.logging_setup import get_logger, setup_logging
from .batch_panel import BatchPanel
from .compliance import ComplianceDialog
from .preview import PreviewController
from .video_canvas import VideoCanvas

logger = get_logger("ui")


class MainWindow(QMainWindow):
    """应用主窗口。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        # ── Apple 风格外框：无边框 + 自绘标题栏 + 圆角窗口 ──
        app = QApplication.instance()
        if app is not None:
            theme.apply_theme(app)
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowTitle(f"{APP_NAME_CN} v{APP_VERSION}  ·  仅限处理已授权视频")
        self.resize(1420, 900)
        self.setMinimumSize(1080, 680)
        self.setAcceptDrops(True)

        self.settings = QSettings(ORG_NAME, APP_ID)
        i18n.load(self.settings)
        self.info: VideoInfo | None = None
        self.video_path: str | None = None
        self.image_path: str | None = None   # 非空表示当前是图片模式
        self.worker: object | None = None   # ProcessWorker / ImageProcessWorker / BatchWorker
        self.detect_worker: DetectWorker | None = None
        self.track_test_worker: TrackTestWorker | None = None
        self._effect: tuple[object, object] | None = None   # (原图 RGB, 效果图 RGB)
        self._showing_effect = False

        self.preview = PreviewController(self)
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_tick)

        self._build_ui()
        self._build_menu()
        self._wire_signals()
        self._restore_settings()
        self._apply_language()

        self.append_log(f"{APP_NAME_CN} v{APP_VERSION} 已启动")
        self.append_log(f"FFmpeg: {ff.ffmpeg_version()}")
        try:
            for line in gpu_report().splitlines():
                self.append_log(line)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"加速能力探测失败：{exc}")
        self.append_log("提示：本工具仅用于处理您拥有版权或已获授权的视频。")

    # ================================================================== #
    # 界面构建
    # ================================================================== #
    def _build_ui(self) -> None:
        # ── 圆角窗口壳：宿主（画阴影）→ shell（圆角底）→ 标题栏 + 内容 ──
        central = WindowHost(self)
        self._host = central
        self._host_layout = QVBoxLayout(central)
        self._host_layout.setContentsMargins(SHADOW_MARGIN, SHADOW_MARGIN, SHADOW_MARGIN, SHADOW_MARGIN + 2)
        self._host_layout.setSpacing(0)
        shell = QFrame(central)
        shell.setObjectName("windowShell")
        self._shell = shell
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        self.titlebar = MacTitleBar(self, shell)
        self.titlebar.menuRequested.connect(self._show_app_menu)
        shell_layout.addWidget(self.titlebar)
        content = QWidget(shell)
        content.setObjectName("contentRoot")
        shell_layout.addWidget(content, 1)
        self._host_layout.addWidget(shell)
        self.setCentralWidget(central)

        root = QHBoxLayout(content)
        root.setContentsMargins(16, 6, 16, 16)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal, content)
        splitter.setHandleWidth(14)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        # ---------- 左：预览 + 播放条 ---------- #
        left = QWidget(splitter)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        self.canvas = VideoCanvas(left)
        left_layout.addWidget(self.canvas, 1)

        transport_bar = QFrame(left)
        transport_bar.setObjectName("transportBar")
        transport = QHBoxLayout(transport_bar)
        transport.setContentsMargins(12, 8, 14, 8)
        transport.setSpacing(6)
        self.btn_play = QPushButton("▶ 播放")
        self.btn_play.setObjectName("mediaPlay")
        self.btn_play.setFixedWidth(88)
        self.btn_play.setCheckable(True)
        self.btn_prev = QPushButton("◀|")
        self.btn_prev.setObjectName("mediaStep")
        self.btn_prev.setFixedWidth(34)
        self.btn_next = QPushButton("|▶")
        self.btn_next.setObjectName("mediaStep")
        self.btn_next.setFixedWidth(34)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setMinimumHeight(22)
        self.lbl_time = QLabel("00:00:00.000 / 00:00:00.000")
        self.lbl_time.setObjectName("timeLabel")
        self.lbl_time.setMinimumWidth(190)
        self.lbl_time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        transport.addWidget(self.btn_play)
        transport.addWidget(self.btn_prev)
        transport.addWidget(self.btn_next)
        transport.addWidget(self.slider, 1)
        transport.addWidget(self.lbl_time)
        left_layout.addWidget(transport_bar)

        hint = QLabel(
            "在画面上按住左键拖动 = 新建区域　|　拖动区域内部 = 移动　|　拖动手柄 = 缩放　|　"
            "Delete = 删除选中　|　方向键 = 微调（Shift 加速）"
        )
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        left_layout.addWidget(hint)

        splitter.addWidget(left)

        # ---------- 右：控制面板 ---------- #
        splitter.addWidget(self._build_panel(splitter))
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([820, 520])

        # ---------- 状态栏 ---------- #
        # 设计上不再使用 QMainWindow 原生状态栏：它是窗口壳之外的独立一条，
        # 会破坏圆角窗口的整体感；状态统一显示在底部的「执行」卡片里。
        self.statusBar().hide()

        # 初始状态：未载入 → 未就绪的控件先置灰
        self._apply_mode_ui()

    def _build_panel(self, parent: QWidget) -> QWidget:
        wrap = QWidget(parent)
        wrap.setObjectName("panelWrap")
        outer = QVBoxLayout(wrap)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        # 固定底栏必须**先**创建：滚动内容里的批量面板会连接
        # self.lbl_status.setText，晚建就会 AttributeError。
        footer = self._build_run_footer(wrap)

        scroll = SmoothScrollArea(wrap)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(430)
        inner = QWidget(scroll)
        inner.setObjectName("panelInner")
        scroll.setWidget(inner)

        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 0, 8, 4)
        layout.setSpacing(14)

        # 模式徽标：一眼看出当前是视频还是图片，以及下一步该做什么
        self.lbl_mode_badge = FadeLabel("未载入  ·  拖入视频或图片开始")
        self.lbl_mode_badge.setObjectName("modeBadge")
        self.lbl_mode_badge.setWordWrap(True)
        layout.addWidget(self.lbl_mode_badge)

        banner = QLabel("仅限用于您拥有版权或已获授权的视频 / 图片，禁止去除他人版权水印或规避平台限制")
        banner.setObjectName("complianceBanner")
        banner.setWordWrap(True)
        layout.addWidget(banner)

        # --- 视频信息 --- #
        grp_info = QGroupBox("视频信息")
        form = QFormLayout(grp_info)
        self.lbl_file = QLabel("未打开")
        self.lbl_file.setWordWrap(True)
        self.lbl_res = QLabel("-")
        self.lbl_fps = QLabel("-")
        self.lbl_dur = QLabel("-")
        self.lbl_codec = QLabel("-")
        self.lbl_audio = QLabel("-")
        form.addRow("文件", self.lbl_file)
        form.addRow("分辨率", self.lbl_res)
        form.addRow("帧率", self.lbl_fps)
        form.addRow("时长", self.lbl_dur)
        form.addRow("编码", self.lbl_codec)
        form.addRow("音轨", self.lbl_audio)
        open_row = QHBoxLayout()
        btn_open = QPushButton("打开视频…")
        btn_open.setMinimumHeight(30)
        btn_open.clicked.connect(self.open_video_dialog)
        btn_open_img = QPushButton("打开图片…")
        btn_open_img.setMinimumHeight(30)
        btn_open_img.clicked.connect(self.open_image_dialog)
        open_row.addWidget(btn_open, 1)
        open_row.addWidget(btn_open_img, 1)
        form.addRow(open_row)
        layout.addWidget(grp_info)

        # --- 水印区域 --- #
        self.grp_region = QGroupBox("水印区域")
        rl = QVBoxLayout(self.grp_region)
        self.lst_regions = QListWidget()
        self.lst_regions.setMaximumHeight(120)
        rl.addWidget(self.lst_regions)

        row = QHBoxLayout()
        self.btn_del_region = QPushButton("删除选中")
        self.btn_clear_region = QPushButton("清空全部")
        row.addWidget(self.btn_del_region)
        row.addWidget(self.btn_clear_region)
        rl.addLayout(row)

        row2 = QHBoxLayout()
        self.cmb_detect = QComboBox()
        self.cmb_detect.addItem("自动检测：时序统计法（无需模型）", "temporal")
        self.cmb_detect.addItem("自动检测：YOLO ONNX（需自训练模型）", "yolo")
        row2.addWidget(self.cmb_detect, 1)
        self.btn_detect = QPushButton("开始检测")
        row2.addWidget(self.btn_detect)
        rl.addLayout(row2)

        row3 = QHBoxLayout()
        self.btn_preview_effect = QPushButton("预览单帧修复效果")
        self.btn_reset_effect = QPushButton("显示原图")
        self.btn_reset_effect.setEnabled(False)
        row3.addWidget(self.btn_preview_effect)
        row3.addWidget(self.btn_reset_effect)
        rl.addLayout(row3)

        # --- 运动水印跟踪 --- #
        self.chk_track = QCheckBox("跟踪运动水印（逐帧重新定位）")
        self.chk_track.setToolTip(
            "水印位置会移动时勾选。\n"
            "跟踪器用「模板匹配 + 相位相关」逐帧定位，比固定位置慢约 30~60%。"
        )
        rl.addWidget(self.chk_track)

        track_row = QHBoxLayout()
        track_row.addWidget(QLabel("搜索半径"))
        self.spn_track_radius = QSpinBox()
        self.spn_track_radius.setRange(4, 120)
        self.spn_track_radius.setValue(16)
        self.spn_track_radius.setSuffix(" px")
        self.spn_track_radius.setToolTip(
            "每帧在预测位置周围多大范围内搜索水印。\n"
            "水印移动越快，这个值要越大（但过大会增加误匹配风险）。"
        )
        track_row.addWidget(self.spn_track_radius)
        track_row.addWidget(QLabel("最低置信度"))
        self.spn_track_score = QDoubleSpinBox()
        self.spn_track_score.setRange(0.10, 0.95)
        self.spn_track_score.setSingleStep(0.05)
        self.spn_track_score.setValue(0.50)
        self.spn_track_score.setToolTip("低于该置信度就认为本帧没找到水印，保持上一帧位置。")
        track_row.addWidget(self.spn_track_score)
        rl.addLayout(track_row)

        track_row2 = QHBoxLayout()
        self.btn_track_test = QPushButton("测试跟踪（先跑一段看可靠性）")
        track_row2.addWidget(self.btn_track_test, 1)
        rl.addLayout(track_row2)

        layout.addWidget(self.grp_region)

        # --- 修复设置 --- #
        grp_fix = QGroupBox("修复设置")
        fix = QFormLayout(grp_fix)

        self.cmb_mode = QComboBox()
        for key, text in INPAINT_MODES.items():
            self.cmb_mode.addItem(text, key)
        fix.addRow("修复模式", self.cmb_mode)

        self.cmb_cv_method = QComboBox()
        self.cmb_cv_method.addItem("TELEA（推荐，边缘更自然）", "telea")
        self.cmb_cv_method.addItem("NS（Navier-Stokes，平滑背景更好）", "ns")
        fix.addRow("快速模式算法", self.cmb_cv_method)

        self.spn_radius = QSpinBox()
        self.spn_radius.setRange(1, 30)
        self.spn_radius.setValue(3)
        self.spn_radius.setToolTip("inpaint 采样半径：越大越平滑，也越容易糊")
        fix.addRow("inpaint 半径", self.spn_radius)

        self.spn_expand = QSpinBox()
        self.spn_expand.setRange(0, 60)
        self.spn_expand.setValue(6)
        self.spn_expand.setToolTip("遮罩向外扩张的像素数，确保覆盖水印羽化边缘")
        fix.addRow("矩形遮罩扩张", self.spn_expand)

        # --- 遮罩模式 --- #
        self.cmb_mask_mode = QComboBox()
        self.cmb_mask_mode.addItem("矩形遮罩（框选区域整块修复）", "rect")
        self.cmb_mask_mode.addItem("贴合水印形状（推荐，保留背景）", "shape")
        self.cmb_mask_mode.setToolTip(
            "矩形遮罩：把框选的矩形整块挖掉再修复。简单，但会把框内完好的背景\n"
            "一并抹掉——水印是细笔画时，可能只有两三成面积真的需要修复。\n\n"
            "贴合水印形状：先分析视频，找出「每一帧都稳定出现」的像素（就是水印\n"
            "本体），只修这些像素。背景结构得以保留，是消除「矩形糊块」的关键。\n\n"
            "前提：水印位置固定。会移动的水印请用上面的跟踪模式。"
        )
        fix.addRow("遮罩模式", self.cmb_mask_mode)

        self.spn_mask_dilate = QSpinBox()
        self.spn_mask_dilate.setRange(0, 20)
        self.spn_mask_dilate.setValue(3)
        self.spn_mask_dilate.setToolTip(
            "贴合遮罩的边缘扩张像素，用来吃掉抗锯齿和压缩产生的浅色边。\n"
            "残留白边就调大，糊得太宽就调小。"
        )
        fix.addRow("贴合边缘扩张", self.spn_mask_dilate)

        model_row = QHBoxLayout()
        self.edt_model = QLineEdit()
        self.edt_model.setPlaceholderText("models/lama_fp32.onnx")
        self.btn_model = QPushButton("…")
        self.btn_model.setFixedWidth(32)
        model_row.addWidget(self.edt_model, 1)
        model_row.addWidget(self.btn_model)
        self.row_model = QWidget()
        self.row_model.setLayout(model_row)
        fix.addRow("LaMa 模型", self.row_model)

        # 默认**关闭**：收益（减少细微闪烁）很微弱，失败模式却很严重——
        # 光流在静止水印处退化 + 反馈回路累积，会留下水印形状的灰色剪影，
        # 看起来像水印根本没去掉。现代 inpaint 逐帧结果已经够稳定。
        self.chk_smooth = QCheckBox("开启光流时序平滑（可能产生重影，默认关闭）")
        self.chk_smooth.setChecked(False)
        self.chk_smooth.setToolTip(
            "把上一帧的修复结果按光流对齐后与当前帧融合，用来压制逐帧修复的细微闪烁。\n\n"
            "默认关闭。它有一个已知的失败模式：水印是静止的，光流在遮罩内会退化，\n"
            "一旦某帧修复偏亮/偏暗，偏差会被反复喂回自己，在画面上留下\n"
            "水印形状的灰色剪影——看起来像水印没去干净。\n\n"
            "只有逐帧结果明显抖动、且背景大片平坦时才建议开启。"
        )
        fix.addRow(self.chk_smooth)

        self.sld_smooth = QSlider(Qt.Horizontal)
        self.sld_smooth.setRange(0, 90)
        self.sld_smooth.setValue(45)
        self.lbl_smooth = QLabel("0.45")
        srow = QHBoxLayout()
        srow.addWidget(self.sld_smooth, 1)
        srow.addWidget(self.lbl_smooth)
        sw = QWidget()
        sw.setLayout(srow)
        fix.addRow("平滑强度", sw)
        layout.addWidget(grp_fix)

        # --- 时间范围 --- #
        # --- 图片设置（仅图片模式可见可用）--- #
        self.grp_image = QGroupBox("图片设置")
        il = QFormLayout(self.grp_image)
        self.cmb_image_mask = QComboBox()
        self.cmb_image_mask.addItem("自动（推荐）：先试形状，不可信则退回矩形", "auto")
        self.cmb_image_mask.addItem("形状遮罩：只修水印笔画（框要画紧）", "shape")
        self.cmb_image_mask.addItem("矩形遮罩：整块修复（最稳，会多修背景）", "rect")
        self.cmb_image_mask.setToolTip(
            "自动模式会在形状无法覆盖全部水印时退回矩形，\n"
            "以保证不把水印留在画面上。"
        )
        il.addRow("遮罩方式", self.cmb_image_mask)

        self.spn_tile = QSpinBox()
        self.spn_tile.setRange(0, 2048)
        self.spn_tile.setValue(480)
        self.spn_tile.setSingleStep(32)
        self.spn_tile.setToolTip(
            "大图分块的单块最长边。水印区域超过它时会自动分块，\n"
            "每块按原生分辨率推理，质量更好；0 表示不分块。"
        )
        il.addRow("分块上限", self.spn_tile)
        il.addRow(QLabel("图片无时间轴，处理完直接写回原格式文件。"))
        layout.addWidget(self.grp_image)

        self.grp_time = QGroupBox("时间范围")
        tl = QGridLayout(self.grp_time)
        self.spn_start = QDoubleSpinBox()
        self.spn_start.setRange(0, 100000)
        self.spn_start.setDecimals(3)
        self.spn_start.setSuffix(" s")
        self.spn_end = QDoubleSpinBox()
        self.spn_end.setRange(0, 100000)
        self.spn_end.setDecimals(3)
        self.spn_end.setSuffix(" s")
        tl.addWidget(QLabel("开始"), 0, 0)
        tl.addWidget(self.spn_start, 0, 1)
        tl.addWidget(QLabel("结束"), 0, 2)
        tl.addWidget(self.spn_end, 0, 3)

        self.btn_set_start = QPushButton("取当前帧")
        self.btn_set_end = QPushButton("取当前帧")
        self.btn_full = QPushButton("全片")
        self.btn_try5 = QPushButton("试跑 5 秒")
        tl.addWidget(self.btn_set_start, 1, 1)
        tl.addWidget(self.btn_set_end, 1, 3)
        tl.addWidget(self.btn_full, 2, 1)
        tl.addWidget(self.btn_try5, 2, 3)

        self.chk_only_range = QCheckBox("只导出该区间（不勾选 = 导出整片，区间外原样保留）")
        tl.addWidget(self.chk_only_range, 3, 0, 1, 4)
        layout.addWidget(self.grp_time)

        # --- 输出设置 --- #
        self.grp_out = QGroupBox("输出设置")
        ol = QFormLayout(self.grp_out)

        # 输出文件夹：给软件一个固定的"落脚点"，不再默认丢回原视频旁边。
        # 原视频可能在只读介质、需要管理员权限的目录、或只读共享上，
        # 那种情况下"存到源目录旁边"必然失败。
        dir_row = QHBoxLayout()
        self.edt_output_dir = QLineEdit()
        self.edt_output_dir.setPlaceholderText("留空则每次输出到原视频所在文件夹")
        self.edt_output_dir.setToolTip(
            "所有处理结果都放到这个文件夹里（文件名仍是 <原文件名>_cleaned.mp4）。\n"
            "留空 = 输出到原视频旁边。\n\n"
            "如果原视频在只读介质、或需要管理员权限的目录（如 Program Files），\n"
            "建议在这里指定一个自己的文件夹，例如 D:\\视频去水印输出"
        )
        self.btn_output_dir = QPushButton("…")
        self.btn_output_dir.setFixedWidth(32)
        self.btn_open_dir = QPushButton("打开")
        self.btn_open_dir.setFixedWidth(48)
        dir_row.addWidget(self.edt_output_dir, 1)
        dir_row.addWidget(self.btn_output_dir)
        dir_row.addWidget(self.btn_open_dir)
        dw = QWidget()
        dw.setLayout(dir_row)
        ol.addRow("输出文件夹", dw)

        out_row = QHBoxLayout()
        self.edt_output = QLineEdit()
        self.btn_output = QPushButton("…")
        self.btn_output.setFixedWidth(32)
        out_row.addWidget(self.edt_output, 1)
        out_row.addWidget(self.btn_output)
        ow = QWidget()
        ow.setLayout(out_row)
        ol.addRow("输出文件", ow)

        self.cmb_encoder = QComboBox()
        for key, text in ENCODER_CHOICES:
            self.cmb_encoder.addItem(text, key)
        ol.addRow("编码器", self.cmb_encoder)

        self.spn_crf = QSpinBox()
        self.spn_crf.setRange(0, 51)
        self.spn_crf.setValue(18)
        self.spn_crf.setToolTip("数值越小画质越好、体积越大；18~23 是常用区间")
        ol.addRow("质量 CRF/CQ", self.spn_crf)

        self.edt_preset = QComboBox()
        for p in ("ultrafast", "veryfast", "faster", "fast", "medium", "slow", "slower"):
            self.edt_preset.addItem(p)
        self.edt_preset.setCurrentText("medium")
        ol.addRow("x264 preset", self.edt_preset)

        self.chk_audio = QCheckBox("保留原音频")
        self.chk_audio.setChecked(True)
        ol.addRow(self.chk_audio)

        self.chk_open_after = QCheckBox("完成后打开输出目录")
        self.chk_open_after.setChecked(True)
        ol.addRow(self.chk_open_after)
        layout.addWidget(self.grp_out)

        # "执行"区不再放在滚动内容里——它必须**始终可见**，
        # 否则参数一多，用户要滚到最底才能点"开始处理"。
        # 实际构建见 _build_run_footer()。

        # --- 批量队列 --- #
        self.batch_panel = BatchPanel(self._collect_template, inner)
        self.batch_panel.set_current_video_provider(lambda: self.video_path)
        self.batch_panel.logMessage.connect(self.append_log)
        self.batch_panel.statusChanged.connect(self.lbl_status.setText)
        layout.addWidget(self.batch_panel)

        # --- 日志 --- #
        grp_log = QGroupBox("日志")
        ll = QVBoxLayout(grp_log)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setObjectName("logView")
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(3000)
        self.txt_log.setMinimumHeight(170)
        ll.addWidget(self.txt_log)
        btn_clear_log = QPushButton("清空日志")
        btn_clear_log.clicked.connect(self.txt_log.clear)
        ll.addWidget(btn_clear_log)
        layout.addWidget(grp_log)

        layout.addStretch(1)

        # 下拉框里的中文选项很长：限制最小宽度，否则窄面板会出现横向滚动条
        for combo in wrap.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)

        outer.addWidget(scroll, 1)
        outer.addWidget(footer)
        return wrap

    def _build_run_footer(self, parent: QWidget) -> QWidget:
        """固定底部执行区：进度 + 状态 + 开始/取消。

        从可滚动内容里拆出来，保证任何时候都能点到主操作。
        """
        box = QGroupBox("执行", parent)
        run = QVBoxLayout(box)
        run.setSpacing(8)

        self.progress = AnimatedProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        run.addWidget(self.progress)

        self.lbl_status = QLabel("就绪")
        self.lbl_status.setObjectName("statusLabel")
        self.lbl_status.setWordWrap(True)
        run.addWidget(self.lbl_status)

        brow = QHBoxLayout()
        brow.setSpacing(10)
        self.btn_start = QPushButton("开始处理")
        self.btn_start.setObjectName("primaryButton")
        self.btn_start.setMinimumHeight(42)
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("cancelButton")
        self.btn_cancel.setMinimumHeight(42)
        self.btn_cancel.setEnabled(False)
        brow.addWidget(self.btn_start, 3)
        brow.addWidget(self.btn_cancel, 1)
        run.addLayout(brow)
        return box

    # ------------------------------------------------------------------ #
    # 模式切换：只让当前模式相关的控件可用
    # ------------------------------------------------------------------ #
    def _apply_mode_ui(self) -> None:
        """按"视频 / 图片 / 未载入"切换控件可用性。

        不隐藏控件（隐藏会让布局跳动、用户也找不到功能），而是**置灰**，
        并配一句说明——既降低误操作，又保留了"这里还有这个能力"的信息。
        """
        is_image = self.image_path is not None
        is_video = self.video_path is not None
        loaded = is_image or is_video

        # 图片专用
        self.grp_image.setEnabled(is_image)

        # 视频专用：时间轴、编码、音轨、跟踪、时序平滑
        for w in (
            getattr(self, "grp_time", None),
            getattr(self, "chk_track", None),
            getattr(self, "btn_track_test", None),
            getattr(self, "chk_smooth", None),
            getattr(self, "cmb_encoder", None),
            getattr(self, "spn_crf", None),
            getattr(self, "edt_preset", None),
            getattr(self, "chk_audio", None),
        ):
            if w is not None:
                w.setEnabled(is_video)

        self.grp_time.setTitle(i18n.tr("时间范围"))

        # 播放/跳帧只对视频有意义：图片模式下整条播放栏停用
        for w in (
            getattr(self, "btn_play", None),
            getattr(self, "btn_prev", None),
            getattr(self, "btn_next", None),
            getattr(self, "slider", None),
        ):
            if w is not None:
                w.setEnabled(is_video)

        if getattr(self, "grp_region", None) is not None:
            self.grp_region.setTitle(i18n.tr("水印区域"))

        # 徽标文案
        if is_image:
            self.lbl_mode_badge.setText(
                i18n.tr("图片模式  ·  在画面上框选水印 → 点「开始处理」")
            )
        elif is_video:
            self.lbl_mode_badge.setText(
                i18n.tr("视频模式  ·  框选水印区域 → 设置参数 → 点「开始处理」")
            )
        else:
            self.lbl_mode_badge.setText(
                i18n.tr("未载入  ·  把视频或图片直接拖进窗口即可")
            )

        self.btn_start.setEnabled(loaded)

    def _build_menu(self) -> None:
        bar = self.menuBar()

        m_file = bar.addMenu("文件(&F)")
        act_open = QAction("打开视频…", self)
        act_open.setShortcut(QKeySequence.Open)
        act_open.triggered.connect(self.open_video_dialog)
        m_file.addAction(act_open)

        act_open_img = QAction("打开图片(&I)…", self)
        act_open_img.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act_open_img.triggered.connect(self.open_image_dialog)
        m_file.addAction(act_open_img)

        act_out = QAction("选择输出文件…", self)
        act_out.triggered.connect(self.choose_output_dialog)
        m_file.addAction(act_out)
        m_file.addSeparator()

        act_quit = QAction("退出", self)
        act_quit.setShortcut(QKeySequence.Quit)
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        m_help = bar.addMenu("帮助(&H)")
        act_comp = QAction("使用须知与合规声明", self)
        act_comp.triggered.connect(self.show_compliance)
        m_help.addAction(act_comp)
        act_log = QAction("打开日志文件夹", self)
        act_log.triggered.connect(self.open_log_folder)
        m_help.addAction(act_log)
        act_about = QAction("关于", self)
        act_about.triggered.connect(self.show_about)
        m_help.addAction(act_about)

        # ---- 设置 → 语言 ---- #
        m_set = bar.addMenu("设置(&S)")
        self.m_lang = FadeMenu("语言 / Language", self)
        m_set.addMenu(self.m_lang)
        self._lang_actions: dict[str, QAction] = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        for code, label in i18n.LANGUAGES:
            act = QAction(label, self)
            act.setCheckable(True)
            act.setChecked(i18n.get_language() == code)
            act.triggered.connect(lambda _checked=False, c=code: self._set_language(c))
            self.m_lang.addAction(act)
            group.addAction(act)
            self._lang_actions[code] = act

        # macOS 没有窗口内的菜单栏：把全部菜单收进标题栏右侧的 ⋯ 按钮
        bar.hide()
        self._app_menu = FadeMenu(self)
        for m in (m_file, m_set, m_help):
            if self._app_menu.actions():
                self._app_menu.addSeparator()
            for act in m.actions():
                sub = act.menu()
                if sub is not None:
                    self._app_menu.addMenu(sub)
                elif act.isSeparator():
                    self._app_menu.addSeparator()
                else:
                    self._app_menu.addAction(act)

    def _show_app_menu(self) -> None:
        """在标题栏 ⋯ 按钮下方弹出主菜单（右对齐按钮）。"""
        menu = self._app_menu
        menu.setMinimumWidth(220)
        btn = self.titlebar.btn_menu
        x = btn.width() - menu.sizeHint().width()
        menu.exec(btn.mapToGlobal(QPoint(x, btn.height() + 6)))

    # ---------------------------------------------------------------- #
    def _set_language(self, code: str) -> None:
        """切换界面语言，立即生效并记住选择。"""
        i18n.set_language(code)
        i18n.save(self.settings)
        self._apply_language()

    def _apply_language(self) -> None:
        """把当前语言应用到整棵控件树（幂等）。"""
        i18n.apply(self)
        if i18n.get_language() == "en":
            self.setWindowTitle(
                f"Video Watermark Cleaner v{APP_VERSION}  ·  Authorized content only"
            )
        else:
            self.setWindowTitle(
                f"{APP_NAME_CN} v{APP_VERSION}  ·  仅限处理已授权视频"
            )
        for code, act in getattr(self, "_lang_actions", {}).items():
            act.setChecked(i18n.get_language() == code)
        if hasattr(self, "titlebar"):
            en = i18n.get_language() == "en"
            self.titlebar.set_title("Video Watermark Cleaner" if en else APP_NAME_CN)
            self.titlebar.set_tooltips(
                i18n.tr("关闭"), i18n.tr("最小化"), i18n.tr("缩放"), i18n.tr("菜单")
            )
        self._apply_mode_ui()
        self.canvas.update()

    # ---------------------------------------------------------------- #
    # 无边框窗口：最大化时收掉阴影边距与圆角；四边拉伸交给系统
    # ---------------------------------------------------------------- #
    def _sync_window_chrome(self) -> None:
        if not hasattr(self, "_host"):
            return
        maxed = self.isMaximized() or self.isFullScreen()
        m = 0 if maxed else SHADOW_MARGIN
        self._host.set_margin(m)
        self._host_layout.setContentsMargins(m, m, m, m + (0 if maxed else 2))
        self._shell.setProperty("windowMaximized", "true" if maxed else "false")
        self._shell.style().unpolish(self._shell)
        self._shell.style().polish(self._shell)
        self._host.update()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # 首次显示：整窗淡入（约 320ms，OutCubic）
        if not getattr(self, "_intro_played", False):
            self._intro_played = True
            self._show_anim = motion.fade_in_window(self)

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.WindowStateChange:
            self._sync_window_chrome()
        super().changeEvent(event)

    def nativeEvent(self, eventType, message):  # noqa: N802
        try:
            et = bytes(eventType) if not isinstance(eventType, bytes) else eventType
        except Exception:  # noqa: BLE001
            et = b""
        if et in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            hit = native_resize_hit_test(self, message)
            if hit is not None:
                return True, hit
        return super().nativeEvent(eventType, message)

    def _wire_signals(self) -> None:
        self.canvas.regionAdded.connect(lambda _r: self._sync_region_list())
        self.canvas.regionChanged.connect(self._sync_region_list)
        self.canvas.selectionChanged.connect(self._on_canvas_selection)

        self.lst_regions.currentRowChanged.connect(self._on_list_selection)
        self.btn_del_region.clicked.connect(self.canvas.remove_selected)
        self.btn_clear_region.clicked.connect(self.canvas.clear_regions)
        self.btn_detect.clicked.connect(self.start_detect)
        self.btn_track_test.clicked.connect(self.start_track_test)
        self.chk_track.toggled.connect(self._on_track_toggled)
        self._on_track_toggled(False)
        self._on_mask_mode_changed()
        self.btn_preview_effect.clicked.connect(self.preview_single_frame)
        self.btn_reset_effect.clicked.connect(self.show_original_frame)

        self.btn_play.toggled.connect(self._on_play_toggled)
        self.btn_prev.clicked.connect(lambda: self.step_frame(-1))
        self.btn_next.clicked.connect(lambda: self.step_frame(1))
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_value_changed)

        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        self.cmb_mask_mode.currentIndexChanged.connect(self._on_mask_mode_changed)
        self.btn_model.clicked.connect(self.choose_model_dialog)
        self.sld_smooth.valueChanged.connect(
            lambda v: self.lbl_smooth.setText(f"{v / 100:.2f}")
        )

        self.btn_set_start.clicked.connect(lambda: self._set_time_from_playhead(self.spn_start))
        self.btn_set_end.clicked.connect(lambda: self._set_time_from_playhead(self.spn_end))
        self.btn_full.clicked.connect(self._set_full_range)
        self.btn_try5.clicked.connect(self._set_try_range)

        self.btn_output.clicked.connect(self.choose_output_dialog)
        self.btn_output_dir.clicked.connect(self.choose_output_dir_dialog)
        self.btn_open_dir.clicked.connect(self.open_output_dir)
        self.btn_start.clicked.connect(self.start_process)
        self.btn_cancel.clicked.connect(self.cancel_process)

        self._on_mode_changed()

    # ================================================================== #
    # 设置持久化
    # ================================================================== #
    def _restore_settings(self) -> None:
        self.settings.beginGroup("ui")
        self.edt_output.setText("")
        self.edt_output_dir.setText(str(self.settings.value("output_dir", "") or ""))
        if not self.edt_output_dir.text().strip():
            # 默认输出到**软件目录下的「输出」文件夹**：
            # 成片集中在一个地方好找，而且一定可写（不会撞权限错误）。
            self.edt_output_dir.setText(str(default_output_root()))
        self.cmb_encoder.setCurrentIndex(max(0, self.cmb_encoder.findData(
            self.settings.value("encoder", "auto"))))
        self.spn_crf.setValue(int(self.settings.value("crf", 18)))
        self.cmb_mode.setCurrentIndex(max(0, self.cmb_mode.findData(
            self.settings.value("mode", "opencv"))))
        self.cmb_mask_mode.setCurrentIndex(max(0, self.cmb_mask_mode.findData(
            self.settings.value("mask_mode", "rect"))))
        self.settings.endGroup()
        self._on_mode_changed()
        self._on_mask_mode_changed()

    def _save_settings(self) -> None:
        self.settings.beginGroup("ui")
        self.settings.setValue("encoder", self.cmb_encoder.currentData())
        self.settings.setValue("crf", self.spn_crf.value())
        self.settings.setValue("mode", self.cmb_mode.currentData())
        self.settings.setValue("mask_mode", self.cmb_mask_mode.currentData())
        self.settings.setValue("output_dir", self.edt_output_dir.text().strip())
        self.settings.setValue("last_dir", str(Path(self.video_path).parent) if self.video_path else "")
        self.settings.endGroup()

    # ================================================================== #
    # 视频导入
    # ================================================================== #
    @staticmethod
    def _dropped_paths(event) -> list[str]:
        out: list[str] = []
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    out.append(url.toLocalFile())
        return out

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        from ..services.image_io import is_image_path

        for path in self._dropped_paths(event):
            if is_supported_video(path) or is_image_path(path) or Path(path).is_dir():
                self.canvas.set_drop_highlight(True)
                event.acceptProposedAction()
                return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.canvas.set_drop_highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        from ..services.image_io import SUPPORTED_EXTS, is_image_path

        self.canvas.set_drop_highlight(False)

        for path in self._dropped_paths(event):
            if is_supported_video(path):
                self.load_video(path)
                event.acceptProposedAction()
                return
            if is_image_path(path):
                self.load_image(path)
                event.acceptProposedAction()
                return
            if Path(path).is_dir():
                # 目录：优先首个视频；没有视频就取首个图片
                vids = sorted(f for f in Path(path).iterdir() if f.is_file() and is_supported_video(str(f)))
                if vids:
                    self.load_video(str(vids[0]))
                    self.append_log(f"[拖放] 目录内含 {len(vids)} 个视频，已载入第一个")
                    event.acceptProposedAction()
                    return
                imgs = sorted(f for f in Path(path).iterdir() if f.is_file() and is_image_path(str(f)))
                if imgs:
                    self.load_image(str(imgs[0]))
                    self.append_log(f"[拖放] 目录内含 {len(imgs)} 张图片，已载入第一张")
                    event.acceptProposedAction()
                    return
        QMessageBox.warning(self, "格式不支持", "仅支持 " + "、".join(sorted(SUPPORTED_VIDEO_EXTS)))

    # ------------------------------------------------------------------ #
    # 图片模式
    # ------------------------------------------------------------------ #
    def open_image_dialog(self) -> None:
        from ..services.image_io import SUPPORTED_EXTS

        last_dir = self.settings.value("ui/last_dir", "", type=str) or ""
        patterns = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTS))
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片文件", last_dir, f"图片文件 ({patterns});;所有文件 (*.*)"
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str) -> None:
        """打开一张图片并在画布上显示，复用现有的框选交互。"""
        from ..services.image_io import load_image

        self.append_log(f"打开图片：{path}")
        try:
            meta = load_image(path)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[错误] {exc}")
            QMessageBox.critical(self, "打开失败", str(exc))
            return

        self.image_path = path
        self.video_path = None
        self.info = None

        self.lbl_file.setText(Path(path).name)
        self.lbl_res.setText(f"{meta.width}×{meta.height}")
        self.lbl_fps.setText(i18n.tr("图片"))
        self.lbl_dur.setText("-")
        self.lbl_codec.setText(meta.ext.lstrip(".").upper())
        self.lbl_audio.setText(i18n.tr("无"))
        self.lbl_time.setText(i18n.tr("图片模式"))

        self.canvas.clear_regions()
        self._sync_region_list()
        self.canvas.set_frame(cv2.cvtColor(meta.bgr, cv2.COLOR_BGR2RGB))
        self.append_log(
            f"[图片] {meta.describe()}"
            + (f" · {meta.note}" if meta.note else "")
        )
        self.append_log("[提示] 在画布上框选水印区域，然后点「开始处理」。")
        self.lbl_status.setText(i18n.tr("图片已载入，请框选水印区域"))
        self._apply_mode_ui()

    def start_image_process(self) -> bool:
        """启动图片去水印任务。返回是否已启动。"""
        from ..services.hardware import detect_vram_budget_gb, select_engine_by_budget
        from ..services.image_pipeline import ImageOptions, ImagePipeline

        regions = self.canvas.regions()
        if not regions:
            QMessageBox.information(self, "提示", "请先在画布上框选水印区域。")
            return True

        out = self.edt_output.text().strip()
        if not out:
            out = str(default_output_path(self.image_path))
            self.edt_output.setText(out)
        out_path = Path(out)
        if out_path.exists():
            reply = QMessageBox.question(
                self, "文件已存在", f"{out_path.name} 已存在，是否覆盖？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return True

        rep = detect_vram_budget_gb()
        self.append_log(f"[硬件] {rep.gpu_name or '无 CUDA GPU'} · 预算 {rep.budget_gb:.2f}GB")
        plan = select_engine_by_budget(rep.budget_gb, has_cuda=rep.has_cuda)

        mask_mode = self.cmb_image_mask.currentData() or "auto"
        opt = ImageOptions(
            regions=list(regions),
            mask_mode=str(mask_mode),
            mask_expand=max(0, int(self.spn_expand.value())),
            tile_max=int(self.spn_tile.value()),
        )
        pipe = ImagePipeline(
            opt, plan=plan, budget_gb=rep.budget_gb,
            models_dir="models", work_dir=str(out_path.parent),
            log=self.append_log,
        )

        self.btn_start.setEnabled(False)
        self.progress.setValue(0)
        self.lbl_status.setText(i18n.tr("正在处理图片…"))
        self.append_log("=" * 60)
        worker = ImageProcessWorker(
            {"pipeline": pipe, "input": self.image_path, "output": str(out_path)}, parent=self
        )
        worker.progressChanged.connect(self._on_progress)
        worker.logMessage.connect(self.append_log)
        worker.finishedOk.connect(self._on_image_finished)
        worker.failed.connect(self._on_image_failed)
        self.worker = worker
        worker.start()
        return True

    def _on_image_finished(self, out_path: str) -> None:
        self.btn_start.setEnabled(True)
        self.progress.setValue(100)
        self.lbl_status.setText(i18n.tr("图片处理完成"))
        self.append_log(f"[完成] 已保存：{out_path}")
        try:
            from ..services.image_io import load_image

            meta = load_image(out_path)
            self.canvas.set_frame(cv2.cvtColor(meta.bgr, cv2.COLOR_BGR2RGB))
        except Exception:  # noqa: BLE001 - 预览失败不影响结果
            pass
        self.worker = None

    def _on_image_failed(self, message: str) -> None:
        self.btn_start.setEnabled(True)
        self.lbl_status.setText(i18n.tr("图片处理失败"))
        self.append_log(f"[失败] {message}")
        QMessageBox.critical(self, "处理失败", message)
        self.worker = None

    def open_video_dialog(self) -> None:
        last_dir = self.settings.value("ui/last_dir", "", type=str) or ""
        patterns = " ".join(f"*{e}" for e in sorted(SUPPORTED_VIDEO_EXTS))
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", last_dir, f"视频文件 ({patterns});;所有文件 (*.*)"
        )
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> None:
        """打开并预览一个视频文件。"""
        self.append_log(f"打开视频：{path}")
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            info = ff.probe(path)
            self.preview.open(path)
        except (FFmpegError, RuntimeError) as exc:
            QGuiApplication.restoreOverrideCursor()
            self.append_log(f"[错误] {exc}")
            QMessageBox.critical(self, "打开失败", str(exc))
            return
        finally:
            if QGuiApplication.overrideCursor() is not None:
                QGuiApplication.restoreOverrideCursor()

        self.video_path = path
        self.image_path = None          # 载入视频即退出图片模式
        self.info = info
        self._apply_mode_ui()

        self.lbl_file.setText(Path(path).name)
        self.lbl_res.setText(info.resolution)
        self.lbl_fps.setText(f"{info.fps:.3f} fps")
        self.lbl_dur.setText(f"{format_hms(info.duration)}（{info.duration:.2f}s）")
        self.lbl_codec.setText(f"{info.video_codec} / {info.pix_fmt}")
        self.lbl_audio.setText(
            f"{info.audio_codec} {info.audio_channels}ch {info.audio_sample_rate}Hz"
            if info.has_audio else "无音轨"
        )

        self.canvas.clear_regions()
        self._effect = None
        self.show_original_frame()

        self.slider.setRange(0, max(0, self.preview.frame_count - 1))
        self.slider.setValue(0)
        self.spn_start.setValue(0.0)
        self.spn_end.setValue(max(0.1, info.duration))
        # 输出路径的确定顺序：
        #   1) 用户指定的「输出文件夹」——优先，且会先探测可写性
        #   2) 原视频所在目录（能写的话）
        #   3) 系统推荐的备用位置（视频/文档/临时目录）
        # 这样即使用户把结果存到受保护目录，也不会一按开始就撞权限错误。
        name = f"{Path(path).stem}_cleaned.mp4"
        wanted = self.edt_output_dir.text().strip()
        out_dir: Path | None = None
        note = ""
        if wanted:
            cand = Path(wanted)
            try:
                cand.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                note = f"指定的输出文件夹不能用（{exc}），已自动换一个位置。"
                self.append_log(f"[警告] {note}")
            else:
                if is_dir_writable(cand):
                    out_dir = cand
                else:
                    note = f"指定的输出文件夹没有写入权限：{cand}，已自动换一个位置。"
                    self.append_log(f"[警告] {note}")
        if out_dir is None:
            out_dir, note = writable_output_dir(path)
            if note:
                self.append_log(f"[提示] {note}")
        self.edt_output.setText(str(out_dir / name))

        frame = self.preview.frame_at(0)
        self.canvas.set_frame(frame)
        self._update_time_label(0)
        self.statusBar().showMessage(f"{info.resolution} · {info.fps:.2f}fps · {info.duration_hms}")

        if info.rotation:
            self.append_log(f"[提示] 源视频含 {info.rotation}° 旋转元数据，预览与处理均使用旋转后的画面。")
        if not info.has_audio:
            self.append_log("[提示] 该视频没有音轨，导出结果将是无声视频。")
        self._on_track_toggled(self.chk_track.isChecked())

    # ================================================================== #
    # 预览 / 播放
    # ================================================================== #
    def _on_play_toggled(self, checked: bool) -> None:
        if not self.preview.is_open:
            self.btn_play.setChecked(False)
            return
        if checked:
            self.btn_play.setText(i18n.tr("⏸ 暂停"))
            interval = int(max(15, min(1000.0 / max(1.0, self.preview.fps), 200)))
            self.play_timer.start(interval)
        else:
            self.btn_play.setText(i18n.tr("▶ 播放"))
            self.play_timer.stop()

    def _on_play_tick(self) -> None:
        frame = self.preview.next_frame()
        if frame is None:
            self.btn_play.setChecked(False)
            return
        self.canvas.set_frame(frame)
        idx = self.preview.current_index
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self._update_time_label(idx)

    def step_frame(self, delta: int) -> None:
        if not self.preview.is_open:
            return
        idx = max(0, min(self.preview.frame_count - 1, self.preview.current_index + delta))
        self._goto_frame(idx)

    def _goto_frame(self, index: int) -> None:
        if not self.preview.is_open:
            return
        frame = self.preview.frame_at(index)
        if frame is None:
            return
        self.canvas.set_frame(frame)
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        self._update_time_label(index)

    def _on_slider_pressed(self) -> None:
        self.btn_play.setChecked(False)

    def _on_slider_released(self) -> None:
        self._goto_frame(self.slider.value())

    def _on_slider_value_changed(self, value: int) -> None:
        if self.play_timer.isActive():
            return
        self._goto_frame(value)

    def _update_time_label(self, index: int) -> None:
        sec = self.preview.index_to_sec(index) if self.preview.is_open else 0.0
        total = self.preview.duration if self.preview.is_open else 0.0
        self.lbl_time.setText(f"{format_hms(sec)} / {format_hms(total)}")

    def show_original_frame(self) -> None:
        if not self.preview.is_open:
            return
        frame = self.preview.frame_at(self.preview.current_index)
        if frame is not None:
            self.canvas.set_frame(frame)
        self._showing_effect = False
        self.btn_reset_effect.setEnabled(False)

    # ================================================================== #
    # 区域列表
    # ================================================================== #
    def _sync_region_list(self) -> None:
        regions = self.canvas.regions()
        self.lst_regions.blockSignals(True)
        self.lst_regions.clear()
        for i, (x, y, w, h) in enumerate(regions):
            item = QListWidgetItem(i18n.tr(f"区域 {i + 1}：x={x}, y={y}, w={w}, h={h}"))
            self.lst_regions.addItem(item)
        self.lst_regions.setCurrentRow(self.canvas.selected_index())
        self.lst_regions.blockSignals(False)
        self.statusBar().showMessage(f"已框选 {len(regions)} 个区域")

    def _on_list_selection(self, row: int) -> None:
        self.canvas.set_selected(row)

    def _on_canvas_selection(self, index: int) -> None:
        self.lst_regions.blockSignals(True)
        self.lst_regions.setCurrentRow(index)
        self.lst_regions.blockSignals(False)

    # ================================================================== #
    # 自动检测
    # ================================================================== #
    def start_detect(self) -> None:
        if not self.video_path:
            QMessageBox.information(self, "提示", "请先打开一个视频文件。")
            return
        if self.detect_worker is not None and self.detect_worker.isRunning():
            return

        method = self.cmb_detect.currentData()
        yolo_model = None
        if method == "yolo":
            yolo_model, _ = QFileDialog.getOpenFileName(
                self, "选择 YOLO ONNX 模型（需为你自己训练的水印检测模型）",
                str(models_dir()), "ONNX 模型 (*.onnx)"
            )
            if not yolo_model:
                return

        self.append_log(f"[检测] 开始自动检测（{method}）…")
        self.btn_detect.setEnabled(False)
        self.lbl_status.setText(i18n.tr("正在自动检测水印区域…"))

        worker = DetectWorker(
            self.video_path,
            method=method,
            start_sec=self.spn_start.value(),
            end_sec=self.spn_end.value(),
            yolo_model=yolo_model,
            parent=self,
        )
        worker.logMessage.connect(self.append_log)
        worker.finishedOk.connect(self._on_detect_done)
        worker.failed.connect(self._on_detect_failed)
        worker.finished.connect(lambda: self.btn_detect.setEnabled(True))
        self.detect_worker = worker
        worker.start()

    def _on_detect_done(self, detections: list) -> None:
        self.lbl_status.setText(i18n.tr("检测完成"))
        if not detections:
            QMessageBox.information(
                self, "未检测到区域",
                "自动检测没有找到稳定的水印候选区域。\n\n"
                "常见原因：水印背景也在运动/变化、水印是半透明渐变、或画面整体静止。\n"
                "请改用手动框选（在画面上按住左键拖动）。",
            )
            return
        existing = self.canvas.regions()
        new_regions = existing + [tuple(d.as_rect()) for d in detections]
        self.canvas.set_regions(new_regions)
        self._sync_region_list()
        self.append_log(f"[检测] 已添加 {len(detections)} 个候选区域，请在画面中确认或微调。")

    def _on_detect_failed(self, message: str) -> None:
        self.append_log(f"[检测失败] {message}")
        self.lbl_status.setText(i18n.tr("检测失败"))
        QMessageBox.warning(self, "自动检测失败", message)

    # ================================================================== #
    # 单帧效果预览
    # ================================================================== #
    def preview_single_frame(self) -> None:
        if not self.preview.is_open:
            QMessageBox.information(self, "提示", "请先打开一个视频文件。")
            return
        regions = self.canvas.regions()
        if not regions:
            QMessageBox.information(self, "提示", "请先框选至少一个水印区域。")
            return

        frame_rgb = self.preview.frame_at(self.preview.current_index)
        if frame_rgb is None:
            return
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            mask = self._make_preview_mask(frame_bgr, regions)
            inpainter = create_inpainter(
                self.cmb_mode.currentData(),
                log=self.append_log,
                prefer_gpu=True,
                method=self.cmb_cv_method.currentData(),
                radius=self.spn_radius.value(),
                model_path=self.edt_model.text().strip() or None,
            )
            try:
                result_bgr = inpainter.inpaint(frame_bgr, mask)
            finally:
                inpainter.close()
        except Exception as exc:  # noqa: BLE001
            QGuiApplication.restoreOverrideCursor()
            self.append_log(f"[预览失败] {exc}")
            QMessageBox.warning(self, "预览失败", str(exc))
            return
        finally:
            if QGuiApplication.overrideCursor() is not None:
                QGuiApplication.restoreOverrideCursor()

        result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
        self._effect = (frame_rgb, result_rgb)
        self._showing_effect = True
        self.canvas.set_frame(result_rgb)
        self.btn_reset_effect.setEnabled(True)
        self.append_log("[预览] 已显示当前帧的修复效果（点击「显示原图」可切回）。")

    def _make_preview_mask(self, frame_bgr, regions) -> "np.ndarray":
        """单帧预览用的遮罩：贴合模式下会真的去分析视频（几秒钟）。"""
        if (self.cmb_mask_mode.currentData() or "rect") != "shape" or not self.video_path:
            return build_mask(frame_bgr.shape, regions, expand=self.spn_expand.value())

        self.append_log("[预览] 正在分析水印形状（约 2~5 秒）…")
        try:
            result = build_shape_mask(
                self.video_path, regions,
                start_sec=float(self.spn_start.value()),
                end_sec=float(self.spn_end.value()),
                dilate=self.spn_mask_dilate.value(),
                log=self.append_log,
            )
            mask = result.mask
            if mask.shape[:2] != frame_bgr.shape[:2]:
                mask = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            return mask
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[预览] 贴合遮罩生成失败（{exc}），本次预览改用矩形遮罩。")
            return build_mask(frame_bgr.shape, regions, expand=self.spn_expand.value())

    # ================================================================== #
    # 时间范围
    # ================================================================== #
    def _set_time_from_playhead(self, spin: QDoubleSpinBox) -> None:
        if not self.preview.is_open:
            return
        spin.setValue(round(self.preview.index_to_sec(self.preview.current_index), 3))

    def _set_full_range(self) -> None:
        if not self.info:
            return
        self.spn_start.setValue(0.0)
        self.spn_end.setValue(round(self.info.duration, 3))

    def _set_try_range(self) -> None:
        if not self.info:
            return
        start = self.spn_start.value()
        self.spn_end.setValue(round(min(self.info.duration, start + 5.0), 3))
        self.chk_only_range.setChecked(True)
        self.append_log("[试跑] 已把范围设置为 5 秒并勾选「只导出该区间」，用于快速验证效果。")

    # ================================================================== #
    # 输出 / 模型选择
    # ================================================================== #
    def choose_output_dir_dialog(self) -> None:
        """选择"输出文件夹"——所有结果都放这里。"""
        start = self.edt_output_dir.text().strip() or suggested_output_dir()
        path = QFileDialog.getExistingDirectory(self, "选择输出文件夹", start)
        if path:
            self.edt_output_dir.setText(path)
            self._refresh_output_name()

    def open_output_dir(self) -> None:
        """在资源管理器里打开输出文件夹（顺便验证它确实可用）。"""
        target = self.edt_output_dir.text().strip()
        if not target:
            out = self.edt_output.text().strip()
            target = str(Path(out).parent) if out else ""
        if not target:
            QMessageBox.information(self, "还没有输出位置", "先打开一个视频，或指定输出文件夹。")
            return
        d = Path(target)
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "打不开", f"{d}\n\n{exc}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _refresh_output_name(self) -> None:
        """只换文件夹，保留原来的文件名（用户手改过的名字不要覆盖）。"""
        if not self.video_path:
            return
        folder = self.edt_output_dir.text().strip()
        if not folder:
            return
        current = Path(self.edt_output.text().strip()) if self.edt_output.text().strip() else None
        name = current.name if current and current.name else f"{Path(self.video_path).stem}_cleaned.mp4"
        self.edt_output.setText(str(Path(folder) / name))

    def choose_output_dialog(self) -> None:
        start = self.edt_output.text().strip() or (
            str(default_output_path(self.video_path)) if self.video_path else ""
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "选择输出文件", start, "MP4 视频 (*.mp4);;MOV 视频 (*.mov);;MKV 视频 (*.mkv)"
        )
        if path:
            self.edt_output.setText(path)

    def choose_model_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 LaMa ONNX 模型", str(models_dir()), "ONNX 模型 (*.onnx)"
        )
        if path:
            self.edt_model.setText(path)

    def _on_mode_changed(self) -> None:
        mode = self.cmb_mode.currentData() if hasattr(self, "cmb_mode") else "opencv"
        # 自适应模式两种后端都会用到：既要 OpenCV 的参数，也要 AI 的模型
        needs_cv = mode in ("opencv", "auto")
        needs_model = mode in ("lama", "auto")
        self.row_model.setEnabled(needs_model)
        self.spn_radius.setEnabled(needs_cv)
        self.cmb_cv_method.setEnabled(needs_cv)
        if needs_model and not self.edt_model.text().strip():
            found = find_model()
            if found:
                self.edt_model.setText(str(found))

    def _on_mask_mode_changed(self) -> None:
        """矩形/贴合两种遮罩模式的参数互斥，只启用当前用到的那一个。"""
        shape = self.cmb_mask_mode.currentData() == "shape"
        self.spn_expand.setEnabled(not shape)
        self.spn_mask_dilate.setEnabled(shape)

    # ================================================================== #
    # 执行任务
    # ================================================================== #
    def _inpaint_params(self) -> tuple[str, dict]:
        """当前选择的修复模式与参数。"""
        mode = self.cmb_mode.currentData()
        params: dict = {}
        if mode == "opencv":
            params = {"method": self.cmb_cv_method.currentData(), "radius": self.spn_radius.value()}
        elif mode == "lama":
            params = {"model_path": self.edt_model.text().strip() or None}
        elif mode == "propainter":
            from ..config import app_root

            params = {"repo_dir": str(app_root() / "external" / "ProPainter")}
        return mode, params

    def _track_params(self) -> dict:
        return {
            "search_radius": self.spn_track_radius.value(),
            "min_score": float(self.spn_track_score.value()),
        }

    def _collect_template(self) -> tuple[list, dict]:
        """给批量队列用的参数模板：(regions, ProcessOptions 公共字段)。

        批量模式下 regions 可以为空（面板会检查：要么有区域，要么开逐文件检测）。
        """
        mode, params = self._inpaint_params()
        kwargs = {
            "inpaint_mode": mode,
            "inpaint_params": params,
            "region_mode": "track" if self.chk_track.isChecked() else "fixed",
            "track_params": self._track_params(),
            "mask_mode": self.cmb_mask_mode.currentData() or "rect",
            "mask_shape_params": {"dilate": self.spn_mask_dilate.value()},
            "start_sec": float(self.spn_start.value()),
            "end_sec": float(self.spn_end.value()),
            "export_only_range": self.chk_only_range.isChecked(),
            "mask_expand": self.spn_expand.value(),
            "temporal_smooth": self.chk_smooth.isChecked(),
            "smooth_strength": self.sld_smooth.value() / 100.0,
            "keep_audio": self.chk_audio.isChecked(),
            "encoder": self.cmb_encoder.currentData(),
            "crf": self.spn_crf.value(),
            "preset": self.edt_preset.currentText(),
        }
        return self.canvas.regions(), kwargs

    def _collect_options(self) -> ProcessOptions | None:
        if not self.video_path or not self.info:
            QMessageBox.information(self, "提示", "请先打开一个视频文件。")
            return None
        regions = self.canvas.regions()
        if not regions:
            QMessageBox.information(self, "提示", "请先在画面上框选水印区域（按住左键拖动）。")
            return None

        output = self.edt_output.text().strip()
        if not output:
            output = str(default_output_path(self.video_path))
            self.edt_output.setText(output)

        start = float(self.spn_start.value())
        end = float(self.spn_end.value())
        if end <= start:
            QMessageBox.warning(self, "参数错误", "结束时间必须大于开始时间。")
            return None

        _regions, kwargs = self._collect_template()
        return ProcessOptions(
            input_path=self.video_path,
            output_path=output,
            regions=regions,
            **kwargs,
        )

    # ================================================================== #
    # 运动水印跟踪
    # ================================================================== #
    def _on_track_toggled(self, checked: bool) -> None:
        self.spn_track_radius.setEnabled(checked)
        self.spn_track_score.setEnabled(checked)
        self.btn_track_test.setEnabled(checked and bool(self.video_path))

    def start_track_test(self) -> None:
        """在真实视频上试跑一小段跟踪，先确认可靠性再正式处理。"""
        if not self.video_path or self.worker is not None and self.worker.isRunning():
            return
        regions = self.canvas.regions()
        if not regions:
            QMessageBox.information(self, "提示", "请先框选至少一个水印区域。")
            return
        if self.track_test_worker is not None and self.track_test_worker.isRunning():
            return

        self.append_log(
            f"[跟踪测试] 试跑 {Path(self.video_path).name}（最多 150 帧，"
            f"搜索半径 {self.spn_track_radius.value()}px）…"
        )
        self.btn_track_test.setEnabled(False)
        self.lbl_status.setText(i18n.tr("正在试跑跟踪…"))

        worker = TrackTestWorker(
            self.video_path, regions,
            start_sec=float(self.spn_start.value()),
            end_sec=float(self.spn_end.value()),
            max_samples=150,
            track_params=self._track_params(),
            parent=self,
        )
        worker.logMessage.connect(self.append_log)
        worker.finishedOk.connect(self._on_track_test_done)
        worker.failed.connect(self._on_track_test_failed)
        worker.finished.connect(lambda: self.btn_track_test.setEnabled(self.chk_track.isChecked()))
        self.track_test_worker = worker
        worker.start()

    def _on_track_test_done(self, stats, final_rects: list) -> None:
        ok, verdict = stats.verdict()
        self.append_log("[跟踪测试] " + verdict.replace("\n", " "))
        self.lbl_status.setText(i18n.tr("跟踪可用" if ok else "跟踪不可靠"))
        box = QMessageBox(self)
        box.setWindowTitle(i18n.tr("跟踪测试结果"))
        box.setIcon(QMessageBox.Information if ok else QMessageBox.Warning)
        box.setText(i18n.tr("✓ 跟踪可用" if ok else "⚠ 跟踪可能不可靠") + "\n\n" + verdict)
        box.setInformativeText(
            f"{stats.summary()}\n\n末帧区域：" +
            "  ".join(f"({x},{y},{w},{h})" for x, y, w, h in final_rects)
        )
        box.exec()

    def _on_track_test_failed(self, message: str) -> None:
        self.append_log(f"[跟踪测试失败] {message}")
        self.lbl_status.setText(i18n.tr("跟踪测试失败"))
        QMessageBox.warning(self, "跟踪测试失败", message)

    def start_process(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "提示", "已有任务正在执行，请先等待或取消。")
            return
        if self.image_path:
            # 图片模式走独立管线（无时间轴/音频），但同样经子进程推理
            if self.start_image_process():
                return
        options = self._collect_options()
        if options is None:
            return

        out_path = Path(options.output_path)
        if out_path.exists():
            reply = QMessageBox.question(
                self, "文件已存在", f"{out_path.name} 已存在，是否覆盖？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        self.btn_play.setChecked(False)
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(0)
        self.lbl_status.setText(i18n.tr("正在处理…"))
        self.append_log("=" * 60)
        self.append_log(f"开始处理：{Path(options.input_path).name} → {out_path.name}")
        self.append_log(
            f"参数：模式={options.inpaint_mode} 区域={len(options.regions)} "
            f"区间={options.start_sec:.2f}~{options.end_sec:.2f}s "
            f"编码器={options.encoder} CRF={options.crf} "
            f"时序平滑={'开' if options.temporal_smooth else '关'}"
        )

        worker = ProcessWorker(options, parent=self)
        worker.progressChanged.connect(self._on_progress)
        worker.logMessage.connect(self.append_log)
        worker.finishedOk.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_finished)
        self.worker = worker
        worker.start()

    def cancel_process(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText(i18n.tr("正在取消…（等待当前帧处理完成）"))
            self.append_log("[取消] 已请求取消任务…")
            self.worker.cancel()

    def _on_progress(self, pct: int, message: str) -> None:
        self.progress.setValue(pct)
        if message:
            self.lbl_status.setText(message)

    def _on_finished(self, output: str) -> None:
        self.progress.setValue(100)
        self.lbl_status.setText(i18n.tr(f"完成：{Path(output).name}"))
        self.statusBar().showMessage(f"处理完成 → {output}")
        self.append_log(f"[成功] 输出文件：{output}")
        QMessageBox.information(self, "处理完成", f"视频已生成：\n{output}")
        if self.chk_open_after.isChecked():
            self._reveal_in_explorer(output)

    def _on_failed(self, message: str) -> None:
        self.lbl_status.setText(i18n.tr("处理失败"))
        self.append_log(f"[失败] {message}")
        QMessageBox.critical(self, "处理失败", message)

    def _on_cancelled(self) -> None:
        self.progress.setValue(0)
        self.lbl_status.setText(i18n.tr("已取消"))
        self.append_log("[取消] 任务已取消，临时文件已清理。")

    def _on_worker_finished(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.worker = None

    @staticmethod
    def _reveal_in_explorer(path: str) -> None:
        """在资源管理器中定位文件。"""
        try:
            p = Path(path)
            if os.name == "nt":
                subprocess.Popen(["explorer", "/select,", str(p)])
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))
        except OSError:
            pass

    # ================================================================== #
    # 其它
    # ================================================================== #
    def append_log(self, message: str) -> None:
        from datetime import datetime

        self.txt_log.appendPlainText(f"[{datetime.now():%H:%M:%S}] {message}")
        logger.info(message)

    def show_compliance(self) -> None:
        ComplianceDialog(self).exec()

    def show_about(self) -> None:
        from ..config import AUTHOR_EMAIL

        if i18n.get_language() == "en":
            body = (
                f"<b>Video Watermark Cleaner v{APP_VERSION}</b><br><br>"
                "Local video/image repair tool built on PySide6 + OpenCV + FFmpeg.<br>"
                "Manual box selection or auto-detection, fast inpaint and LaMa quality "
                "repair; images are repaired in native-resolution tiles.<br><br>"
                "<b style='color:#c0392b;'>Use only on content you own or are authorized "
                "to edit.</b><br>"
                "Do not remove copyright notices or attribution, or evade platform "
                "moderation.<br><br>"
                f"Feedback / contact: <a href='mailto:{AUTHOR_EMAIL}'>{AUTHOR_EMAIL}</a>"
            )
        else:
            body = (
                f"<b>{APP_NAME_CN} v{APP_VERSION}</b><br><br>"
                "本地视频 / 图片画面修复工具，基于 PySide6 + OpenCV + FFmpeg。<br>"
                "支持手动框选 / 自动检测水印区域，快速 inpaint 与高质量 LaMa 修复；"
                "图片支持分块原生分辨率修复。<br><br>"
                "<b style='color:#c0392b;'>仅限处理您拥有版权或已获授权的视频 / 图片。</b><br>"
                "禁止用于去除他人版权水印、来源标识或规避平台限制。<br><br>"
                f"问题反馈 / 联系作者：<a href='mailto:{AUTHOR_EMAIL}'>{AUTHOR_EMAIL}</a>"
            )
        QMessageBox.about(self, i18n.tr("关于"), body)

    def open_log_folder(self) -> None:
        from ..config import user_data_dir

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(user_data_dir() / "logs")))

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker is not None and self.worker.isRunning():
            reply = QMessageBox.question(
                self, "任务进行中", "处理任务尚未完成，确定要退出吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.cancel()
            self.worker.wait(4000)
        if self.detect_worker is not None and self.detect_worker.isRunning():
            self.detect_worker.wait(2000)
        if self.track_test_worker is not None and self.track_test_worker.isRunning():
            self.track_test_worker.wait(2000)
        # 批量队列也要收干净，否则后台线程会拖住进程退出
        self.batch_panel.close_worker()
        self.preview.close()
        self._save_settings()
        super().closeEvent(event)


def run_app(argv: list[str] | None = None) -> int:
    """启动 GUI 应用。"""
    setup_logging()
    app = QApplication(argv if argv is not None else sys.argv)
    theme.apply_theme(app)
    app.setApplicationName(APP_NAME_CN)
    app.setOrganizationName(ORG_NAME)
    app.setApplicationVersion(APP_VERSION)

    if not ComplianceDialog.ensure_accepted(None):
        return 0

    window = MainWindow()
    window.show()

    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        window.load_video(sys.argv[1])

    return app.exec()
