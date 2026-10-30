"""批量队列：用同一套参数处理多个视频。

典型场景：
- 同一台设备/同一机位录制的多个片段，水印位置和样式完全一致；
- 同一批素材需要统一清理，逐个在界面里点太慢。

设计要点：
- **参数模板 + 逐项覆盖**：`BatchOptions.template` 存 ProcessOptions 的公共字段，
  每项只覆盖 input/output/regions，避免 12 个字段到处复制。
- **失败不中断**：默认 continue_on_error，单个文件失败只标记该项并继续，
  最后在报告里汇总（批量跑 50 个文件，第 3 个失败不该让后面 47 个白等）。
- **可选并行**：jobs > 1 时用线程池。每个 Pipeline 实例完全独立
  （各自的 VideoCapture、FFmpeg 子进程、临时目录），所以线程级并行是安全的；
  但要注意 CPU/显存/磁盘带宽会互相竞争，一般 2~4 就够。
- **可选逐文件自动检测**：不同视频水印位置略有差异时用。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..config import SUPPORTED_VIDEO_EXTS, default_output_path
from .detector import detect_static_overlay
from .pipeline import CancelledError, Pipeline, ProcessOptions

# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
#: 队列项状态
PENDING, RUNNING, DONE, FAILED, SKIPPED, CANCELLED = (
    "pending", "running", "done", "failed", "skipped", "cancelled",
)

STATUS_TEXT = {
    PENDING: "等待中",
    RUNNING: "处理中",
    DONE: "已完成",
    FAILED: "失败",
    SKIPPED: "已跳过",
    CANCELLED: "已取消",
}


@dataclass
class BatchItem:
    """队列中的单个视频。"""

    input_path: str
    output_path: str = ""
    status: str = PENDING
    message: str = ""
    progress: int = 0
    elapsed: float = 0.0

    def __post_init__(self) -> None:
        if not self.output_path:
            self.output_path = str(default_output_path(self.input_path))

    @property
    def name(self) -> str:
        return Path(self.input_path).name

    def label(self) -> str:
        """界面列表里显示的一行文本。"""
        status = STATUS_TEXT.get(self.status, self.status)
        tail = f" — {self.message}" if self.message else ""
        if self.status == RUNNING:
            return f"[{self.progress:3d}%] {self.name}{tail}"
        if self.status == DONE:
            return f"[完成 {self.elapsed:.0f}s] {self.name}"
        return f"[{status}] {self.name}{tail}"


@dataclass
class BatchOptions:
    """一次批量任务的全部参数。"""

    items: list[BatchItem]
    #: ProcessOptions 的公共字段（regions / inpaint_mode / inpaint_params / ... ），
    #: 不含 input_path / output_path（这两项逐项覆盖）
    template: dict = field(default_factory=dict)

    jobs: int = 1
    skip_existing: bool = True
    detect_per_file: bool = False
    continue_on_error: bool = True
    #: 逐文件自动检测时传给 detect_static_overlay 的参数
    detect_params: dict = field(default_factory=dict)

    def validate(self) -> None:
        if not self.items:
            raise ValueError("批量队列为空，请先添加视频文件。")
        if not self.template.get("regions") and not self.detect_per_file:
            raise ValueError("未指定水印区域，且未开启逐文件自动检测。")


@dataclass
class BatchReport:
    """批量结果汇总。"""

    total: int = 0
    done: int = 0
    failed: int = 0
    skipped: int = 0
    cancelled: int = 0
    elapsed: float = 0.0
    outputs: list[str] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"共 {self.total} 个", f"成功 {self.done}"]
        if self.skipped:
            parts.append(f"跳过 {self.skipped}")
        if self.failed:
            parts.append(f"失败 {self.failed}")
        if self.cancelled:
            parts.append(f"取消 {self.cancelled}")
        parts.append(f"耗时 {self.elapsed:.0f}s")
        return " | ".join(parts)


# --------------------------------------------------------------------------- #
# 文件收集
# --------------------------------------------------------------------------- #
def collect_video_files(
    target: str | Path,
    *,
    recursive: bool = False,
    extensions: Sequence[str] | None = None,
) -> list[str]:
    """从目录或列表文件收集视频路径。

    - 传入目录：扫描其中的视频文件（默认不递归）
    - 传入 .txt：每行一个路径（# 开头为注释，支持相对路径）
    - 传入单个视频文件：直接返回
    """
    p = Path(target)
    exts = {e.lower() for e in (extensions or SUPPORTED_VIDEO_EXTS)}

    if p.is_dir():
        it = p.rglob("*") if recursive else p.glob("*")
        files = sorted(str(f) for f in it if f.is_file() and f.suffix.lower() in exts)
        return files

    if p.is_file() and p.suffix.lower() in {".txt", ".list"}:
        base = p.parent
        out: list[str] = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip().strip('"')
            if not line or line.startswith("#"):
                continue
            cand = Path(line)
            if not cand.is_absolute():
                cand = base / cand
            if cand.is_file():
                out.append(str(cand))
        return out

    if p.is_file():
        return [str(p)]
    raise FileNotFoundError(f"路径不存在：{target}")


def make_items(
    files: Sequence[str],
    *,
    output_dir: str | Path | None = None,
    suffix: str = "_cleaned",
) -> list[BatchItem]:
    """由文件列表构造队列项。"""
    items: list[BatchItem] = []
    for f in files:
        if output_dir:
            src = Path(f)
            out = Path(output_dir) / f"{src.stem}{suffix}.mp4"
        else:
            out = default_output_path(f)
        items.append(BatchItem(input_path=str(f), output_path=str(out)))
    return items


# --------------------------------------------------------------------------- #
# 执行器
# --------------------------------------------------------------------------- #
class BatchRunner:
    """顺序 / 并行执行批量队列。"""

    def __init__(
        self,
        options: BatchOptions,
        *,
        log: Callable[[str], None] | None = None,
        on_item: Callable[[int, BatchItem], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ):
        self.opt = options
        self._log = log or (lambda _m: None)
        self._on_item = on_item or (lambda _i, _item: None)
        self._is_cancelled = is_cancelled or (lambda: False)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    def _emit(self, index: int, item: BatchItem) -> None:
        with self._lock:
            self._on_item(index, item)

    def _log_line(self, msg: str) -> None:
        with self._lock:
            self._log(msg)

    # ------------------------------------------------------------------ #
    def _process_one(self, index: int, item: BatchItem, report: BatchReport) -> None:
        item.status = RUNNING
        item.progress = 0
        item.message = ""
        self._emit(index, item)

        src = Path(item.input_path)
        out = Path(item.output_path)
        t0 = time.time()

        try:
            if self._is_cancelled():
                raise CancelledError("用户取消")

            if not src.is_file():
                raise FileNotFoundError(f"源文件不存在：{src}")

            if self._is_cancelled():
                raise CancelledError("用户取消")

            if out.exists():
                if self.opt.skip_existing:
                    item.status = SKIPPED
                    item.message = "输出已存在"
                    with self._lock:
                        report.skipped += 1
                    self._log_line(f"[跳过] {src.name}（输出已存在）")
                    self._emit(index, item)
                    return
                self._log_line(f"[覆盖] {src.name}（输出已存在）")

            out.parent.mkdir(parents=True, exist_ok=True)

            # ---- 区域：优先逐文件自动检测 ----
            regions = list(self.opt.template.get("regions") or [])
            if self.opt.detect_per_file:
                self._log_line(f"[检测] {src.name}：自动检测水印区域…")
                dets = detect_static_overlay(
                    str(src), log=self._log_line, **dict(self.opt.detect_params or {})
                )
                if dets:
                    regions = [tuple(d.as_rect()) for d in dets]
                    self._log_line(
                        f"[检测] {src.name}：命中 {len(dets)} 个区域 "
                        + " ".join(f"({d.x},{d.y},{d.w},{d.h})" for d in dets)
                    )
                elif not regions:
                    raise RuntimeError(
                        "自动检测未找到水印区域，请改用固定区域模式（--rect）"
                    )
                else:
                    self._log_line(f"[检测] {src.name}：未命中，回退到固定区域")

            if not regions:
                raise RuntimeError("没有可用的水印区域")

            # ---- 组装任务 ----
            # template 里可能同时带着 regions/input_path/output_path（CLI 直接塞进去的），
            # 这三项必须由下面显式传参覆盖，否则会 "got multiple values for keyword argument"。
            kwargs = dict(self.opt.template)
            kwargs.pop("input_path", None)
            kwargs.pop("output_path", None)
            kwargs.pop("regions", None)
            opts = ProcessOptions(
                input_path=str(src),
                output_path=str(out),
                regions=regions,
                **kwargs,
            )

            pipeline = Pipeline(
                opts,
                log=self._log_line,
                progress=lambda pct, msg, i=index, it=item: self._progress(i, it, pct, msg),
                is_cancelled=self._is_cancelled,
            )
            result = pipeline.run()

            item.status = DONE
            item.progress = 100
            item.elapsed = time.time() - t0
            with self._lock:
                report.done += 1
                report.outputs.append(result)
            self._log_line(f"[完成] {src.name} → {out.name}（{item.elapsed:.0f}s）")

        except CancelledError:
            item.status = CANCELLED
            item.message = "已取消"
            with self._lock:
                report.cancelled += 1
            self._log_line(f"[取消] {src.name}")
        except Exception as exc:  # noqa: BLE001 - 单个文件失败不应中断整批
            item.status = FAILED
            item.elapsed = time.time() - t0
            item.message = f"{type(exc).__name__}: {exc}"[:200]
            with self._lock:
                report.failed += 1
                report.errors.append((src.name, item.message))
            self._log_line(f"[失败] {src.name}：{item.message}")
            if not self.opt.continue_on_error:
                raise

        self._emit(index, item)

    def _progress(self, index: int, item: BatchItem, pct: int, msg: str) -> None:
        item.progress = int(pct)
        item.message = msg
        self._emit(index, item)

    # ------------------------------------------------------------------ #
    def run(self) -> BatchReport:
        self.opt.validate()
        report = BatchReport(total=len(self.opt.items))
        t0 = time.time()

        jobs = max(1, int(self.opt.jobs))
        self._log_line(
            f"[批量] 开始处理 {report.total} 个文件"
            f"（并行 {jobs}，跳过已存在={'是' if self.opt.skip_existing else '否'}，"
            f"逐文件检测={'是' if self.opt.detect_per_file else '否'}）"
        )

        if jobs == 1:
            for i, item in enumerate(self.opt.items):
                if self._is_cancelled():
                    item.status = CANCELLED
                    item.message = "用户取消整批"
                    report.cancelled += 1
                    self._emit(i, item)
                    continue
                try:
                    self._process_one(i, item, report)
                except CancelledError:
                    item.status = CANCELLED
                    report.cancelled += 1
                    self._emit(i, item)
                except Exception:  # noqa: BLE001 - continue_on_error=False 时冒泡
                    break
        else:
            with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="vwc-batch") as pool:
                futures = [
                    pool.submit(self._process_one, i, item, report)
                    for i, item in enumerate(self.opt.items)
                ]
                for fut in futures:
                    try:
                        fut.result()
                    except Exception:  # noqa: BLE001
                        if not self.opt.continue_on_error:
                            break

        report.elapsed = time.time() - t0
        self._log_line("[批量] " + report.summary())
        if report.errors:
            self._log_line("[批量] 失败明细：")
            for name, err in report.errors:
                self._log_line(f"    {name}: {err}")
        return report
