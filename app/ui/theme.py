"""macOS / Apple 风格的外观主题。

Qt 默认的 Windows 风格与 Apple 的视觉语言差别很大。本模块只做"外观"：
统一字体、配色、圆角、留白与控件绘制，不改动任何功能逻辑。

设计要点
--------
- **配色**：窗口底色 #F5F5F7，卡片纯白，文字 #1D1D1F，次级文字 #6E6E73，
  描边 rgba(0,0,0,.08)；强调色使用 Apple 系统蓝 #007AFF。
- **层次**：白卡片浮在浅灰底上（类似 macOS「系统设置」的分组列表），
  预览区用深色圆角画布（类似 QuickTime / 照片的深色内容区）。
- **控件**：7~12px 圆角、1px 发丝描边、无重阴影；勾选框用蓝底白勾；
  下拉箭头 / 微调箭头换成细线 chevron；滚动条变成细窄的浮层样式。
- **字重**：界面文字用系统中可用的最接近 SF Pro 的字体，
  颜色与字号承担层级，而不是大量加粗。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from ..config import app_root, bundle_root

#: Apple 系统色（Light 外观）
ACCENT = "#007AFF"
ACCENT_HOVER = "#0A84FF"
ACCENT_PRESSED = "#0062CC"
WINDOW_BG = "#F5F5F7"
CARD_BG = "#FFFFFF"
TEXT = "#1D1D1F"
TEXT_SECONDARY = "#6E6E73"
TEXT_TERTIARY = "#8E8E93"
SEPARATOR = "rgba(0, 0, 0, 0.08)"
CONTROL_BORDER = "#D2D2D7"
CANVAS_BG = "#141416"

#: 优先使用 SF Pro；Windows 上没有时退回 Segoe UI Variable / Segoe UI，中文由系统字体补全
_FONT_CANDIDATES = (
    "SF Pro Text",
    "SF Pro Display",
    "PingFang SC",
    "Segoe UI Variable Text",
    "Segoe UI Variable Display",
    "Segoe UI",
    "Microsoft YaHei UI",
)


def _asset(*parts: str) -> str:
    """定位主题用的 SVG 图标（源码运行与打包运行都能找到）。"""
    for base in (app_root(), bundle_root()):
        p = base.joinpath("assets", "ui", *parts)
        if p.is_file():
            return str(p).replace("\\", "/")
    return ""


def _url(path: str) -> str:
    return f'url("{path}")' if path else "none"


def ui_font() -> QFont:
    """挑一个本机真实存在、最接近 Apple 系统的界面字体。"""
    available = set(QFontDatabase.families())
    family = next((f for f in _FONT_CANDIDATES if f in available), "Segoe UI")
    font = QFont(family)
    font.setPixelSize(13)
    # 等价于 macOS 的常规字重（400）；不要用 Qt 的 Bold 去加粗整张界面
    font.setWeight(QFont.Weight.Normal)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


def build_stylesheet() -> str:
    check = _url(_asset("check.svg"))
    down = _url(_asset("chevron-down.svg"))
    up = _url(_asset("chevron-up.svg"))
    return f"""
/* ───────────── 基础 ───────────── */
QWidget {{
    color: {TEXT};
    font-size: 13px;
}}
QMainWindow, QDialog, QMessageBox {{
    background: transparent;
}}
QDialog, QMessageBox {{
    background: {WINDOW_BG};
}}
QFrame#windowShell {{
    background: {WINDOW_BG};
    border: 1px solid rgba(0, 0, 0, 0.12);
    border-radius: 12px;
}}
QFrame#windowShell[windowMaximized="true"] {{
    border-radius: 0px;
    border: none;
}}QWidget#contentRoot {{
    background: transparent;
}}
QLabel {{
    background: transparent;
    color: {TEXT};
}}
QLabel[role="hint"] {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
}}
QLabel[role="secondary"] {{
    color: {TEXT_SECONDARY};
}}
QLabel#statusLabel {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
}}

/* ───────────── 标题栏 ───────────── */
QWidget#titleBar {{
    background: transparent;
}}
QLabel#titleLabel {{
    color: {TEXT};
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#chromeMenuButton {{
    border: none;
    background: transparent;
    color: {TEXT_SECONDARY};
    border-radius: 6px;
    padding: 0px;
    font-size: 17px;
    font-weight: 700;
    min-height: 0px;
}}
QPushButton#chromeMenuButton:hover {{
    background: rgba(0, 0, 0, 0.06);
    color: {TEXT};
}}
QPushButton#chromeMenuButton:pressed {{
    background: rgba(0, 0, 0, 0.10);
}}
QPushButton#chromeMenuButton::menu-indicator {{
    image: none;
    width: 0px;
}}

/* ───────────── 菜单（标题栏 ⋯ 弹出的主菜单）───────────── */
QMenu {{
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.10);
    border-radius: 10px;
    padding: 6px;
}}
QMenu::item {{
    padding: 6px 28px 6px 12px;
    border-radius: 6px;
    color: {TEXT};
}}
QMenu::item:selected {{
    background: {ACCENT};
    color: #FFFFFF;
}}
QMenu::item:disabled {{
    color: {TEXT_TERTIARY};
}}
QMenu::separator {{
    height: 1px;
    background: rgba(0, 0, 0, 0.08);
    margin: 5px 8px;
}}
QMenu::indicator {{
    width: 14px;
    height: 14px;
}}
QMenuBar {{
    background: transparent;
    color: {TEXT};
}}

/* ───────────── 可滚动面板 ───────────── */
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QWidget#panelInner {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px 0px 2px 0px;
}}
QScrollBar::handle:vertical {{
    background: rgba(0, 0, 0, 0.16);
    border-radius: 4px;
    min-height: 28px;
    margin: 0px 2px;
}}
QScrollBar::handle:vertical:hover {{
    background: rgba(0, 0, 0, 0.28);
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
    background: transparent;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0px 2px;
}}
QScrollBar::handle:horizontal {{
    background: rgba(0, 0, 0, 0.16);
    border-radius: 4px;
    min-width: 28px;
    margin: 2px 0px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
    background: transparent;
}}
QSplitter::handle {{
    background: transparent;
    width: 14px;
}}

/* ───────────── 卡片（分组）───────────── */
QGroupBox {{
    background: {CARD_BG};
    border: 1px solid rgba(0, 0, 0, 0.07);
    border-radius: 12px;
    margin-top: 10px;
    padding: 18px 14px 14px 14px;
    font-weight: 600;
    color: {TEXT};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 4px;
    top: 0px;
    padding: 0px 4px 2px 4px;
    color: {TEXT};
    background: transparent;
    font-weight: 600;
}}
QGroupBox::indicator {{
    width: 16px;
    height: 16px;
}}

/* ───────────── 按钮 ───────────── */
QPushButton {{
    background: #FFFFFF;
    color: {TEXT};
    border: 1px solid {CONTROL_BORDER};
    border-radius: 8px;
    padding: 5px 12px;
    min-height: 24px;
    font-weight: 500;
}}
QPushButton:hover {{
    background: #F7F7F9;
    border-color: #C2C2C7;
}}
QPushButton:pressed {{
    background: #ECECF0;
    border-color: #B8B8BE;
}}
QPushButton:disabled {{
    background: #F5F5F7;
    color: #B0B0B6;
    border-color: #E5E5EA;
}}
QPushButton:focus {{
    border: 1px solid {ACCENT};
}}
QPushButton#primaryButton {{
    background: {ACCENT};
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 10px 18px;
    font-weight: 600;
    font-size: 14px;
}}
QPushButton#primaryButton:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton#primaryButton:pressed {{
    background: {ACCENT_PRESSED};
}}
QPushButton#primaryButton:disabled {{
    background: #BBD9F7;
    color: #FFFFFF;
}}
QPushButton:default {{
    background: {ACCENT};
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 6px 16px;
    font-weight: 600;
}}
QPushButton:default:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton:default:pressed {{
    background: {ACCENT_PRESSED};
}}
QPushButton:default:disabled {{
    background: #BBD9F7;
    color: #FFFFFF;
}}
QPushButton#cancelButton {{
    border-radius: 10px;
    padding: 10px 16px;
    font-size: 14px;
}}
QPushButton#mediaPlay {{
    background: {ACCENT};
    color: #FFFFFF;
    border: none;
    border-radius: 15px;
    padding: 4px 10px;
    min-height: 22px;
    font-weight: 600;
}}
QPushButton#mediaPlay:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton#mediaPlay:pressed {{
    background: {ACCENT_PRESSED};
}}
QPushButton#mediaPlay:disabled {{
    background: #D6D6DC;
    color: #FFFFFF;
}}
QPushButton#mediaStep {{
    background: transparent;
    color: {TEXT};
    border: none;
    border-radius: 15px;
    padding: 4px 2px;
    min-height: 22px;
    font-weight: 600;
    font-size: 12px;
}}
QPushButton#mediaStep:hover {{
    background: #F0F0F3;
}}
QPushButton#mediaStep:pressed {{
    background: #E3E3E8;
}}
QPushButton#mediaStep:disabled {{
    color: #C7C7CC;
}}

/* ───────────── 播放控制条 ───────────── */
QFrame#transportBar {{
    background: {CARD_BG};
    border: 1px solid rgba(0, 0, 0, 0.07);
    border-radius: 12px;
}}
QLabel#timeLabel {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
    font-weight: 500;
}}

/* ───────────── 输入控件 ───────────── */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: #FFFFFF;
    color: {TEXT};
    border: 1px solid {CONTROL_BORDER};
    border-radius: 7px;
    padding: 4px 8px;
    min-height: 22px;
    selection-background-color: {ACCENT};
    selection-color: #FFFFFF;
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: #B9B9C0;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {ACCENT};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background: #F5F5F7;
    color: #AEAEB2;
    border-color: #E5E5EA;
}}
QComboBox {{
    padding-right: 26px;
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 26px;
    border: none;
    background: transparent;
}}
QComboBox::down-arrow {{
    image: {down};
    width: 10px;
    height: 6px;
}}
QComboBox QAbstractItemView {{
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.10);
    border-radius: 8px;
    padding: 4px;
    outline: none;
    selection-background-color: {ACCENT};
    selection-color: #FFFFFF;
}}
QSpinBox, QDoubleSpinBox {{
    padding-right: 22px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 20px;
    margin: 2px 2px 0px 0px;
    border: none;
    border-radius: 4px;
    background: transparent;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 20px;
    margin: 0px 2px 2px 0px;
    border: none;
    border-radius: 4px;
    background: transparent;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: #ECECF0;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: {up};
    width: 8px;
    height: 5px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: {down};
    width: 8px;
    height: 5px;
}}
QSpinBox::up-arrow:disabled, QSpinBox::down-arrow:disabled,
QDoubleSpinBox::up-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
    image: none;
}}

/* ───────────── 勾选框 ───────────── */
QCheckBox {{
    spacing: 8px;
    color: {TEXT};
    background: transparent;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid #C7C7CC;
    border-radius: 4px;
    background: #FFFFFF;
}}
QCheckBox::indicator:hover {{
    border-color: #98989D;
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    image: {check};
}}
QCheckBox::indicator:disabled {{
    background: #F2F2F5;
    border-color: #E0E0E5;
}}
QCheckBox::indicator:checked:disabled {{
    background: #BBD9F7;
    border-color: #BBD9F7;
    image: {check};
}}
QCheckBox:disabled {{
    color: #AEAEB2;
}}

/* ───────────── 滑块 ───────────── */
QSlider::groove:horizontal {{
    height: 4px;
    background: #D2D2D7;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 18px;
    height: 18px;
    margin: -8px 0px;
    border-radius: 9px;
    background: #FFFFFF;
    border: 1px solid #C7C7CC;
}}
QSlider::handle:horizontal:hover {{
    border-color: #A0A0A7;
}}
QSlider::handle:horizontal:disabled {{
    background: #F5F5F7;
    border-color: #DCDCE1;
}}
QSlider::sub-page:horizontal:disabled {{
    background: #C7C7CC;
}}

/* ───────────── 进度条 ───────────── */
QProgressBar {{
    background: #E5E5EA;
    border: none;
    border-radius: 4px;
    min-height: 8px;
    max-height: 8px;
    color: transparent;
    font-size: 1px;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 4px;
}}

/* ───────────── 列表 ───────────── */
QListWidget {{
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.07);
    border-radius: 8px;
    padding: 4px;
    outline: none;
}}
QListWidget::item {{
    color: {TEXT};
    padding: 6px 8px;
    border-radius: 6px;
}}
QListWidget::item:hover {{
    background: #F5F5F7;
}}
QListWidget::item:selected {{
    background: #E8F3FF;
    color: #0062CC;
}}

/* ───────────── 日志控制台（深色，像 Xcode 控制台）───────────── */
QPlainTextEdit#logView {{
    background: #1C1C1E;
    color: #E5E5EA;
    border: none;
    border-radius: 10px;
    padding: 10px;
    selection-background-color: {ACCENT};
    selection-color: #FFFFFF;
    font-family: "SF Mono", "Menlo", "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
}}

/* ───────────── 徽标 / 提示条 ───────────── */
QLabel#modeBadge {{
    background: #E8F3FF;
    color: #0062CC;
    border: none;
    border-radius: 10px;
    padding: 9px 12px;
    font-weight: 600;
    font-size: 12px;
}}
QLabel#complianceBanner {{
    background: #FFF8E8;
    color: #855A00;
    border: 1px solid #FFE8BF;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 12px;
}}
QLabel#sectionHint {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
}}
QToolTip {{
    background: #FFFFFF;
    color: {TEXT};
    border: 1px solid {CONTROL_BORDER};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12px;
}}

/* ───────────── 对话框内容 ───────────── */
QTextBrowser {{
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 10px;
    padding: 8px;
}}
"""


def apply_theme(app: QApplication | None = None) -> None:
    """把 Apple 风格主题应用到整个应用（幂等，可重复调用）。"""
    app = app or QApplication.instance()
    if app is None:
        return
    app.setStyle("Fusion")
    app.setFont(ui_font())
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(WINDOW_BG))
    palette.setColor(QPalette.ColorRole.Base, QColor(CARD_BG))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(palette)
    app.setStyleSheet(build_stylesheet())
    # 交互动效（按钮按压反馈等）；可用 VWC_DISABLE_ANIMATIONS=1 全局关闭
    from . import motion

    motion.install(app)
