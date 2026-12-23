"""界面语言：中 / 英。

设计取舍
--------
- **不重建界面**：界面文案仍按中文创建；切换语言时遍历控件，把文本换成
  英文（或还原），避免把 100+ 个 `setText` 调用点全改成 `tr()`。
- **按“原文”翻译**：每个控件第一次被翻译时记下中文原文（`_ORIG`），
  切回中文时精确还原，不会出现来回切换后文案漂移。
- **动态文案**：形如 `区域 1：x=…`、`队列：3 个` 这类在运行时拼出来的文本，
  用正则模板翻译（见 `_PATTERNS`）。
- **日志不动**：处理日志来自核心算法层，保持中文；界面与对话框跟随语言。
"""

from __future__ import annotations

import re
from typing import Any

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QTabWidget,
    QTableWidget,
    QWidget,
)

LANGUAGES = (("zh", "中文"), ("en", "English"))
DEFAULT_LANGUAGE = "zh"
_SETTINGS_KEY = "ui/language"

_LANG = DEFAULT_LANGUAGE


def get_language() -> str:
    return _LANG


def set_language(code: str) -> None:
    global _LANG
    _LANG = code if code in dict(LANGUAGES) else DEFAULT_LANGUAGE


def load(settings: QSettings | None = None) -> None:
    settings = settings or QSettings("LocalTools", "VideoWatermarkCleaner")
    set_language(str(settings.value(_SETTINGS_KEY, DEFAULT_LANGUAGE)))


def save(settings: QSettings | None = None) -> None:
    settings = settings or QSettings("LocalTools", "VideoWatermarkCleaner")
    settings.setValue(_SETTINGS_KEY, _LANG)
    settings.sync()


# --------------------------------------------------------------------------- #
# 文案表：中文原文 → English。键按空白归一化后匹配。
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    return " ".join(text.split())


_RAW_EN: dict[str, str] = {
    # ---- 窗口 / 模式 ----
    "仅限处理已授权视频": "Authorized content only",
    "未载入  ·  拖入视频或图片开始": "Nothing loaded  ·  drag in a video or image",
    "未载入  ·  把视频或图片直接拖进窗口即可": "Nothing loaded  ·  drop a video or image here",
    "图片模式  ·  在画面上框选水印 → 点「开始处理」": "Image mode  ·  box the watermark → click Start",
    "视频模式  ·  框选水印区域 → 设置参数 → 点「开始处理」": "Video mode  ·  box the watermark → tune options → click Start",
    "② 水印区域（固定位置，全片复用）": "2. Watermark region (fixed, reused for the whole clip)",
    "② 水印区域（整图复用）": "2. Watermark region (reused for the whole image)",
    "① 视频信息": "1. Media info",
    "② 水印区域": "2. Watermark region",
    "③ 修复设置": "3. Repair settings",
    "④ 处理时间范围": "4. Time range",
    "④ 处理时间范围（图片无时间轴，已停用）": "4. Time range (no timeline for images)",
    "⑤ 输出设置": "5. Output",
    "⑥ 批量队列": "6. Batch queue",
    "⑦ 日志": "7. Log",
    "图片设置": "Image settings",
    "图片": "Image",
    "视频": "Video",
    # ---- 按钮 ----
    "▶ 播放": "▶ Play",
    "⏸ 暂停": "⏸ Pause",
    "开始处理": "Start",
    "停止": "Stop",
    "开始": "Start",
    "执行": "Run",
    "取消": "Cancel",
    "打开": "Open",
    "打开视频…": "Open video…",
    "打开图片…": "Open image…",
    "打开图片(&I)…": "Open &image…",
    "选择输出文件…": "Choose output file…",
    "打开日志文件夹": "Open log folder",
    "关于": "About",
    "退出": "Exit",
    "开始检测": "Detect",
    "取当前帧": "Use current frame",
    "加入当前视频": "Add to this video",
    "删除选中": "Delete selected",
    "删除该区域": "Delete this region",
    "清空所有区域": "Clear all regions",
    "清空全部": "Clear all",
    "移除选中": "Remove selected",
    "清空队列": "Clear queue",
    "清空日志": "Clear log",
    "开始队列": "Start queue",
    "添加文件…": "Add files…",
    "添加文件夹…": "Add folder…",
    "预览单帧修复效果": "Preview one frame",
    "显示原图": "Show original",
    "测试跟踪（先跑一段看可靠性）": "Test tracking (short run)",
    "试跑 5 秒": "Test 5 s",
    "跳过已存在": "Skip existing",
    # ---- 复选框 / 选项 ----
    "保留原音频": "Keep original audio",
    "只导出该区间（不勾选 = 导出整片，区间外原样保留）":
        "Export this range only (unchecked = full clip, rest untouched)",
    "跟踪运动水印（逐帧重新定位）": "Track moving watermark (per-frame)",
    "逐文件自动检测区域": "Detect regions per file",
    "完成后打开输出目录": "Open output folder when done",
    "开启光流时序平滑（可能产生重影，默认关闭）":
        "Optical-flow temporal smoothing (may ghost; off by default)",
    "并行": "Parallel",
    "全片": "Whole clip",
    "无": "None",
    "就绪": "Ready",
    "形状遮罩：只修水印笔画（框要画紧）": "Shape mask: repair watermark strokes only (tight box)",
    "矩形遮罩（框选区域整块修复）": "Rect mask (repair the whole box)",
    "贴合水印形状（推荐，保留背景）": "Fit watermark shape (recommended, keeps background)",
    "自动（推荐）：先试形状，不可信则退回矩形":
        "Auto (recommended): try shape, fall back to rect",
    "自动检测：时序统计法（无需模型）": "Auto-detect: temporal statistics (no model)",
    "自动检测：YOLO ONNX（需自训练模型）": "Auto-detect: YOLO ONNX (needs custom model)",
    "TELEA（推荐，边缘更自然）": "TELEA (recommended, smoother edges)",
    "NS（Navier-Stokes，平滑背景更好）": "NS (Navier-Stokes, better for smooth areas)",
    # ---- 标签 / 说明 ----
    "inpaint 采样半径：越大越平滑，也越容易糊":
        "Inpaint radius: larger = smoother but blurrier",
    "数值越小画质越好、体积越大；18~23 是常用区间":
        "Lower = better quality and larger file; 18–23 is typical",
    "搜索半径": "Search radius",
    "最低置信度": "Min confidence",
    "低于该置信度就认为本帧没找到水印，保持上一帧位置。":
        "Below this score the frame is treated as lost; previous position is kept.",
    "每帧在预测位置周围多大范围内搜索水印。":
        "How far around the predicted position to search each frame.",
    "水印移动越快，这个值要越大（但过大会增加误匹配风险）。":
        "Faster watermark motion needs a larger radius (too large raises false matches).",
    "水印位置会移动时勾选。": "Enable if the watermark moves.",
    "跟踪器用「模板匹配 + 相位相关」逐帧定位，比固定位置慢约 30~60%。":
        "Template matching + phase correlation per frame; ~30–60% slower than fixed.",
    "遮罩向外扩张的像素数，确保覆盖水印羽化边缘":
        "Pixels to grow the mask, to cover feathered edges",
    "贴合遮罩的边缘扩张像素，用来吃掉抗锯齿和压缩产生的浅色边。 残留白边就调大，糊得太宽就调小。":
        "Edge dilation for the shape mask; increase if a light fringe remains, decrease if too wide.",
    "大图分块的单块最长边。水印区域超过它时会自动分块， 每块按原生分辨率推理，质量更好；0 表示不分块。":
        "Longest edge per tile. Larger regions are split and repaired at native resolution; 0 disables tiling.",
    "对每个文件单独跑一次水印检测。 适合水印位置略有差异的素材；同一机位的素材不需要开，能省不少时间。":
        "Run detection once per file. Useful when positions differ; skip it for same-camera batches.",
    "同时处理几个文件。CPU/磁盘会互相竞争，建议 2~4。":
        "Files processed in parallel. CPU/disk contend; 2–4 is a good range.",
    "用当前「区域 + 修复 + 输出」设置为模板，批量处理多个视频。同一机位/同一批素材最适用。":
        "Use current region/repair/output settings as a template for many videos.",
    "所有处理结果都放到这个文件夹里（文件名仍是 <原文件名>_cleaned.mp4）。":
        "All results go here (named <original>_cleaned.mp4).",
    "留空 = 输出到原视频旁边。": "Empty = next to the source video.",
    "留空则每次输出到原视频所在文件夹": "Empty = output next to each source file",
    "如果原视频在只读介质、或需要管理员权限的目录（如 Program Files）， 建议在这里指定一个自己的文件夹，例如 D:\\视频去水印输出":
        "If the source is read-only or needs admin rights (e.g. Program Files), pick your own folder here.",
    "图片无时间轴，处理完直接写回原格式文件。":
        "No timeline for images; the file is written back in its original format.",
    "矩形遮罩：整块修复（最稳，会多修背景）":
        "Rect mask: repair the whole box (safest, repairs extra background)",
    "自动模式会在形状无法覆盖全部水印时退回矩形， 以保证不把水印留在画面上。":
        "Auto mode falls back to a rectangle when the shape misses part of the watermark.",
    "矩形遮罩：把框选的矩形整块挖掉再修复。简单，但会把框内完好的背景 一并抹掉——水印是细笔画时，可能只有两三成面积真的需要修复。":
        "Rect mask removes the whole box, including healthy background; for thin strokes only a fraction needs repair.",
    "贴合水印形状：先分析视频，找出「每一帧都稳定出现」的像素（就是水印 本体），只修这些像素。背景结构得以保留，是消除「矩形糊块」的关键。 前提：水印位置固定。会移动的水印请用上面的跟踪模式。":
        "Shape mask finds pixels that persist in every frame (the watermark itself) and repairs only those, preserving background structure. Requires a fixed watermark; use tracking if it moves.",
    "把上一帧的修复结果按光流对齐后与当前帧融合，用来压制逐帧修复的细微闪烁。 默认关闭。它有一个已知的失败模式：水印是静止的，光流在遮罩内会退化， 一旦某帧修复偏亮/偏暗，偏差会被反复喂回自己，在画面上留下 水印形状的灰色剪影——看起来像水印没去干净。 只有逐帧结果明显抖动、且背景大片平坦时才建议开启。":
        "Blends the previous repaired frame (flow-aligned) to suppress flicker. Off by default: flow degenerates inside a static watermark and can build up a ghost.",
    # ---- 状态 / 对话框 ----
    "使用须知与合规声明": "Usage Notice & Compliance",
    "我已阅读并同意：仅将本工具用于我拥有版权或已获授权的视频":
        "I agree to use this tool only on content I own or am authorized to edit",
    "同意并继续": "Agree and continue",
    "图片已载入，请框选水印区域": "Image loaded — box the watermark",
    "正在处理图片…": "Processing image…",
    "图片处理完成": "Image done",
    "图片处理失败": "Image failed",
    "正在自动检测水印区域…": "Detecting watermark region…",
    "检测完成": "Detection done",
    "检测失败": "Detection failed",
    "正在试跑跟踪…": "Testing tracker…",
    "跟踪可用": "Tracking looks usable",
    "跟踪不可靠": "Tracking looks unreliable",
    "跟踪测试失败": "Tracker test failed",
    "跟踪测试结果": "Tracker test result",
    "正在处理…": "Processing…",
    "正在取消…（等待当前帧处理完成）": "Cancelling… (waiting for the current frame)",
    "正在停止…（等待当前帧处理完）": "Stopping… (waiting for the current frame)",
    "处理失败": "Processing failed",
    "已取消": "Cancelled",
    "批量处理完成": "Batch finished",
    "队列处理中…": "Queue running…",
    "队列失败": "Queue failed",
    "队列已停止": "Queue stopped",
    "未打开": "Not open",
    "结束": "Done",
    "帮助(&H)": "&Help",
    "文件(&F)": "&File",
    "设置(&S)": "&Settings",
    "语言 / Language": "Language",
    # ---- 表单标签 ----
    "文件": "File",
    "时长": "Duration",
    "帧率": "FPS",
    "分辨率": "Resolution",
    "音轨": "Audio",
    "修复模式": "Repair mode",
    "快速模式算法": "Fast algorithm",
    "inpaint 半径": "Inpaint radius",
    "矩形遮罩扩张": "Rect mask expand",
    "贴合边缘扩张": "Shape edge expand",
    "平滑强度": "Smoothing strength",
    "输出文件": "Output file",
    "输出文件夹": "Output folder",
    "编码器": "Encoder",
    "编码": "Codec",
    "质量 CRF/CQ": "Quality CRF/CQ",
    "遮罩方式": "Mask mode",
    "遮罩模式": "Mask mode",
    "分块上限": "Tile max size",
    "LaMa 模型": "LaMa model",
    # ---- 下拉框条目 ----
    "快速模式 · OpenCV inpaint（最快，难帧会糊）":
        "Fast · OpenCV inpaint (quickest; hard frames blur)",
    "高质量模式 · LaMa 全程 AI（画质最稳定，推荐）":
        "High quality · LaMa AI on every frame (most stable, recommended)",
    "自适应模式 · 难帧用 AI（更快，但方法切换可能有轻微跳变）":
        "Adaptive · AI on hard frames (faster; may switch slightly)",
    "视频级模式 · ProPainter（需外部环境）":
        "Video-level · ProPainter (external environment required)",
    "自动（优先硬件，失败回退 CPU）": "Auto (prefer hardware, fall back to CPU)",
    "CPU · libx264（兼容性最好）": "CPU · libx264 (best compatibility)",
    "NVIDIA · h264_nvenc": "NVIDIA · h264_nvenc",
    "NVIDIA · hevc_nvenc（H.265，体积更小）": "NVIDIA · hevc_nvenc (H.265, smaller)",
    "Intel · h264_qsv": "Intel · h264_qsv",
    "AMD · h264_amf": "AMD · h264_amf",
    "CPU · libx265（H.265）": "CPU · libx265 (H.265)",
    # ---- 新版卡片标题 / 窗口控件 ----
    "视频信息": "Media info",
    "水印区域": "Watermark region",
    "修复设置": "Repair",
    "时间范围": "Time range",
    "输出设置": "Output",
    "日志": "Log",
    "批量队列": "Batch queue",
    "执行": "Run",
    "关闭": "Close",
    "最小化": "Minimize",
    "缩放": "Zoom",
    "菜单": "Menu",
    # ---- 画布与提示 ----
    "把视频或图片直接拖到这里": "Drop a video or image here",
    "松手即可载入": "Release to load",
    "或者点右侧的「打开视频 / 打开图片」 视频：MP4 / MOV / AVI / MKV / WEBM 图片：PNG / JPG / WEBP / BMP / TIFF 载入后在画面上按住左键拖动即可框选水印区域":
        "Or use “Open video / Open image” on the right\n"
        "Video: MP4 / MOV / AVI / MKV / WEBM\n"
        "Image: PNG / JPG / WEBP / BMP / TIFF\n"
        "Then drag on the frame to box the watermark",
    "在画面上按住左键拖动 = 新建区域 | 拖动区域内部 = 移动 | 拖动手柄 = 缩放 | Delete = 删除选中 | 方向键 = 微调（Shift 加速）":
        "Drag on the frame to draw a region  |  Drag inside to move  |  Drag handles to resize  |  "
        "Delete to remove  |  Arrow keys to nudge (Shift = faster)",
    "仅限用于您拥有版权或已获授权的视频 / 图片，禁止去除他人版权水印或规避平台限制":
        "Use only on video/image content you own or are authorized to edit. "
        "Do not remove others' copyright watermarks or evade platform restrictions.",
}

_EN: dict[str, str] = {_norm(k): v for k, v in _RAW_EN.items()}

#: 运行时拼接的动态文案（中 → 英）
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^区域 (\d+)：x=(\d+), y=(\d+), w=(\d+), h=(\d+)$"),
     r"Region \1: x=\2, y=\3, w=\4, h=\5"),
    (re.compile(r"^区域 (\d+)$"), r"Region \1"),
    (re.compile(r"^队列：(\d+) 个$"), r"Queue: \1"),
    (re.compile(r"^完成：(.+)$"), r"Done: \1"),
    (re.compile(r"^处理完成：(.+)$"), r"Done: \1"),
    (re.compile(r"^处理失败：(.+)$"), r"Failed: \1"),
    (re.compile(r"^共 (\d+) 个文件$"), r"\1 file(s)"),
    (re.compile(r"^画面 (\d+)×(\d+)$"), r"Frame \1×\2"),
)


def tr(text: str) -> str:
    """把一句中文界面文案翻成当前语言（没有译文就原样返回）。"""
    if _LANG != "en" or not text:
        return text
    key = _norm(text)
    hit = _EN.get(key)
    if hit is not None:
        return hit
    for pat, repl in _PATTERNS:
        if pat.match(key):
            return pat.sub(repl, key)
    return text


# --------------------------------------------------------------------------- #
# 遍历控件并替换 / 还原
# --------------------------------------------------------------------------- #
_ORIG: dict[tuple[int, int, int], str] = {}


def _nodes(root: QWidget) -> list[tuple[str, Any, int]]:
    out: list[tuple[str, Any, int]] = []
    for w in root.findChildren(QWidget):
        if isinstance(w, QGroupBox):
            out.append(("group", w, 0))
        elif isinstance(w, (QLabel, QAbstractButton)):
            out.append(("text", w, 0))
        elif isinstance(w, QLineEdit):
            out.append(("placeholder", w, 0))
        elif isinstance(w, QMenu):
            out.append(("menu", w, 0))
        elif isinstance(w, QComboBox):
            out.extend(("combo", w, i) for i in range(w.count()))
        elif isinstance(w, QTabWidget):
            out.extend(("tab", w, i) for i in range(w.count()))
        elif isinstance(w, QListWidget):
            out.extend(("listitem", w, i) for i in range(w.count()))
        elif isinstance(w, QTableWidget) and w.columnCount() > 0:
            out.extend(("header", w, i) for i in range(w.columnCount()))
    for act in root.findChildren(QAction):
        out.append(("action", act, 0))
    return out


def _get(kind: str, obj: Any, idx: int) -> str:
    if kind == "group":
        return obj.title()
    if kind in ("text",):
        return obj.text()
    if kind == "placeholder":
        return obj.placeholderText()
    if kind in ("menu", "action"):
        return obj.text() if kind == "action" else obj.title()
    if kind == "combo":
        return obj.itemText(idx)
    if kind == "tab":
        return obj.tabText(idx)
    if kind == "listitem":
        item = obj.item(idx)
        return item.text() if item else ""
    if kind == "header":
        item = obj.horizontalHeaderItem(idx)
        return item.text() if item else ""
    return ""


def _set(kind: str, obj: Any, idx: int, text: str) -> None:
    if kind == "group":
        obj.setTitle(text)
    elif kind == "text":
        obj.setText(text)
    elif kind == "placeholder":
        obj.setPlaceholderText(text)
    elif kind == "menu":
        obj.setTitle(text)
    elif kind == "action":
        obj.setText(text)
    elif kind == "combo":
        obj.setItemText(idx, text)
    elif kind == "tab":
        obj.setTabText(idx, text)
    elif kind == "listitem":
        item = obj.item(idx)
        if item is not None:
            item.setText(text)
    elif kind == "header":
        item = obj.horizontalHeaderItem(idx)
        if item is not None:
            item.setText(text)


def apply(root: QWidget) -> None:
    """按当前语言刷新整棵控件树（幂等，可反复调用）。"""
    for kind, obj, idx in _nodes(root):
        cur = _get(kind, obj, idx)
        if not cur or cur.startswith("<"):      # 跳过 HTML 富文本
            continue
        key = (hash(kind), id(obj), idx)
        if _LANG == "en":
            if key not in _ORIG:
                _ORIG[key] = cur
            want = tr(_ORIG[key])
        else:
            want = _ORIG.get(key, cur)
        if want != cur:
            try:
                _set(kind, obj, idx, want)
            except Exception:  # noqa: BLE001 - 单个控件失败不影响整体
                pass


__all__ = ["LANGUAGES", "apply", "get_language", "load", "save", "set_language", "tr"]
