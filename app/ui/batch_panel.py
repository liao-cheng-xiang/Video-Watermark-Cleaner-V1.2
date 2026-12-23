"""批量队列面板。

独立成一个模块而不是塞进 main_window.py：
主窗口已经很长了，而批量队列有自己完整的状态机（列表、进度、worker 生命周期），
拆出来更好维护，也方便单独测试。

与主窗口的契约只有两个：
1. 构造时注入 `options_provider()`，返回 (regions, kwargs) —— 即"当前这套参数"；
2. 通过信号把日志/状态抛出去，自己不弹模态框（除了结束汇总）。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..config import SUPPORTED_VIDEO_EXTS, is_supported_video
from . import i18n
from .motion import AnimatedProgressBar
from ..core.batch import (
    CANCELLED,
    DONE,
    FAILED,
    RUNNING,
    SKIPPED,
    STATUS_TEXT,
    BatchItem,
    BatchOptions,
    collect_video_files,
    make_items,
)
from ..core.worker import BatchWorker


class BatchPanel(QGroupBox):
    """批量处理队列：添加多个视频，用同一套参数依次（或并行）处理。"""

    logMessage = Signal(str)
    statusChanged = Signal(str)

    def __init__(self, options_provider: Callable[[], tuple[list, dict]], parent=None):
        super().__init__("批量队列", parent)
        self._provider = options_provider
        self.items: list[BatchItem] = []
        self.worker: BatchWorker | None = None
        self._last_dir = ""

        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        hint = QLabel(
            "用当前「区域 + 修复 + 输出」设置为模板，批量处理多个视频。"
            "同一机位/同一批素材最适用。"
        )
        hint.setWordWrap(True)
        hint.setProperty("role", "hint")
        layout.addWidget(hint)

        self.lst = QListWidget()
        self.lst.setMinimumHeight(110)
        self.lst.setSelectionMode(QListWidget.ExtendedSelection)
        layout.addWidget(self.lst)

        row = QHBoxLayout()
        self.btn_add_files = QPushButton("添加文件…")
        self.btn_add_dir = QPushButton("添加文件夹…")
        self.btn_add_current = QPushButton("加入当前视频")
        row.addWidget(self.btn_add_files)
        row.addWidget(self.btn_add_dir)
        row.addWidget(self.btn_add_current)
        layout.addLayout(row)

        row2 = QHBoxLayout()
        self.btn_remove = QPushButton("移除选中")
        self.btn_clear = QPushButton("清空队列")
        row2.addWidget(self.btn_remove)
        row2.addWidget(self.btn_clear)
        self.lbl_count = QLabel("队列：0 个")
        row2.addWidget(self.lbl_count, 1)
        layout.addLayout(row2)

        opts = QHBoxLayout()
        self.chk_skip = QCheckBox("跳过已存在")
        self.chk_skip.setChecked(True)
        self.chk_detect_each = QCheckBox("逐文件自动检测区域")
        self.chk_detect_each.setToolTip(
            "对每个文件单独跑一次水印检测。\n"
            "适合水印位置略有差异的素材；同一机位的素材不需要开，能省不少时间。"
        )
        opts.addWidget(self.chk_skip)
        opts.addWidget(self.chk_detect_each)
        opts.addWidget(QLabel("并行"))
        self.spn_jobs = QSpinBox()
        self.spn_jobs.setRange(1, 8)
        self.spn_jobs.setValue(1)
        self.spn_jobs.setToolTip("同时处理几个文件。CPU/磁盘会互相竞争，建议 2~4。")
        opts.addWidget(self.spn_jobs)
        opts.addStretch(1)
        layout.addLayout(opts)

        self.progress = AnimatedProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedHeight(8)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)

        self.lbl_status = QLabel("就绪")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setProperty("role", "hint")
        layout.addWidget(self.lbl_status)

        run = QHBoxLayout()
        self.btn_start = QPushButton("开始队列")
        self.btn_start.setMinimumHeight(34)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.setEnabled(False)
        run.addWidget(self.btn_start, 2)
        run.addWidget(self.btn_stop, 1)
        layout.addLayout(run)

        self.btn_add_files.clicked.connect(self._on_add_files)
        self.btn_add_dir.clicked.connect(self._on_add_dir)
        self.btn_add_current.clicked.connect(self._on_add_current)
        self.btn_remove.clicked.connect(self._on_remove)
        self.btn_clear.clicked.connect(self._on_clear)
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)

    # ================================================================== #
    # 队列操作（主窗口也可调用）
    # ================================================================== #
    def set_current_video_provider(self, provider: Callable[[], str | None]) -> None:
        self._current_video = provider

    def add_paths(self, paths: list[str], *, output_dir: str | None = None) -> int:
        """把文件/目录加进队列，返回新增数量。"""
        added: list[str] = []
        for p in paths:
            try:
                found = collect_video_files(p) if Path(p).is_dir() else [p]
            except (FileNotFoundError, OSError):
                continue
            for f in found:
                if is_supported_video(f) and all(it.input_path != f for it in self.items):
                    added.append(f)

        if added:
            self.items.extend(make_items(added, output_dir=output_dir))
            self._refresh()
        return len(added)

    def _refresh(self) -> None:
        self.lst.clear()
        for item in self.items:
            self.lst.addItem(QListWidgetItem(item.label()))
        self.lbl_count.setText(i18n.tr(f"队列：{len(self.items)} 个"))
        if self.worker is None or not self.worker.isRunning():
            self._update_progress()

    def _update_progress(self) -> None:
        if not self.items:
            self.progress.setValue(0)
            return
        finished = sum(1 for it in self.items if it.status in (DONE, FAILED, SKIPPED, CANCELLED))
        current = sum(it.progress for it in self.items if it.status == RUNNING)
        pct = int((finished * 100 + current) / len(self.items))
        self.progress.setValue(min(100, pct))

    # ================================================================== #
    # 事件
    # ================================================================== #
    def _on_add_files(self) -> None:
        patterns = " ".join(f"*{e}" for e in sorted(SUPPORTED_VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "添加视频到队列", self._last_dir, f"视频文件 ({patterns});;所有文件 (*.*)"
        )
        if files:
            self._last_dir = str(Path(files[0]).parent)
            n = self.add_paths(files)
            self.logMessage.emit(f"[队列] 添加 {n} 个文件")

    def _on_add_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择包含视频的文件夹", self._last_dir)
        if d:
            self._last_dir = d
            n = self.add_paths([d])
            self.logMessage.emit(f"[队列] 从 {d} 添加 {n} 个文件")

    def _on_add_current(self) -> None:
        getter = getattr(self, "_current_video", None)
        cur = getter() if callable(getter) else None
        if not cur:
            QMessageBox.information(self, "提示", "当前没有打开的视频。")
            return
        n = self.add_paths([cur])
        self.logMessage.emit(f"[队列] {'已加入当前视频' if n else '当前视频已在队列中'}")

    def _on_remove(self) -> None:
        rows = sorted((self.lst.row(i) for i in self.lst.selectedItems()), reverse=True)
        for r in rows:
            if 0 <= r < len(self.items):
                self.items.pop(r)
        self._refresh()

    def _on_clear(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.items.clear()
        self.progress.setValue(0)
        self.lbl_status.setText(i18n.tr("就绪"))
        self._refresh()

    # ================================================================== #
    # 执行
    # ================================================================== #
    def start(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        if not self.items:
            QMessageBox.information(self, "提示", "队列为空，请先添加视频。")
            return

        regions, kwargs = self._provider()
        if not regions and not self.chk_detect_each.isChecked():
            QMessageBox.information(
                self, "提示",
                "当前没有框选任何区域。\n"
                "请先在主界面框选水印区域，或勾选「逐文件自动检测区域」。",
            )
            return

        # 重置状态
        for item in self.items:
            item.status = "pending"
            item.progress = 0
            item.message = ""
            item.elapsed = 0.0
        self._refresh()
        self.progress.setValue(0)

        template = dict(kwargs)
        template["regions"] = list(regions)
        options = BatchOptions(
            items=self.items,
            template=template,
            jobs=self.spn_jobs.value(),
            skip_existing=self.chk_skip.isChecked(),
            detect_per_file=self.chk_detect_each.isChecked(),
            continue_on_error=True,
        )

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.setEnabled(True)
        self.lbl_status.setText(i18n.tr("队列处理中…"))
        self.statusChanged.emit("队列处理中…")

        worker = BatchWorker(options, parent=self)
        worker.itemUpdated.connect(self._on_item_updated)
        worker.logMessage.connect(self.logMessage.emit)
        worker.finishedOk.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_done)
        self.worker = worker
        worker.start()

    def stop(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.btn_stop.setEnabled(False)
            self.lbl_status.setText(i18n.tr("正在停止…（等待当前帧处理完）"))
            self.worker.cancel()
            self.logMessage.emit("[队列] 已请求停止，正在收尾…")

    # ================================================================== #
    def _on_item_updated(self, index: int, status: str, progress: int, message: str) -> None:
        if not (0 <= index < len(self.items)):
            return
        item = self.items[index]
        item.status = status
        item.progress = progress
        item.message = message
        if 0 <= index < self.lst.count():
            self.lst.item(index).setText(item.label())
        self._update_progress()

    def _on_finished(self, report) -> None:
        self.progress.setValue(100)
        self.lbl_status.setText(report.summary())
        self.statusChanged.emit(report.summary())
        text = report.summary()
        if report.errors:
            text += "\n\n失败明细：\n" + "\n".join(f"• {n}: {e}" for n, e in report.errors[:10])
            if len(report.errors) > 10:
                text += f"\n… 另有 {len(report.errors) - 10} 个失败"
        box = QMessageBox(self)
        box.setWindowTitle("批量处理完成")
        box.setIcon(QMessageBox.Warning if report.failed else QMessageBox.Information)
        box.setText(text)
        box.exec()

    def _on_failed(self, message: str) -> None:
        self.lbl_status.setText(i18n.tr("队列失败"))
        self.logMessage.emit(f"[队列失败] {message}")
        QMessageBox.critical(self, "批量处理失败", message)

    def _on_cancelled(self) -> None:
        self.lbl_status.setText(i18n.tr("队列已停止"))
        self.logMessage.emit("[队列] 已停止")

    def _on_worker_done(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.worker = None
        self._refresh()

    # ================================================================== #
    def close_worker(self, timeout_ms: int = 4000) -> None:
        """窗口关闭时调用，确保后台线程不会拖住进程退出。"""
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(timeout_ms)

    @staticmethod
    def status_text(status: str) -> str:
        return STATUS_TEXT.get(status, status)
