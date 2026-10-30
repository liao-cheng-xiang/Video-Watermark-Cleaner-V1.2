"""DiffuEraser Engine：扩散范式对照（**默认不启用**）。

启用门槛（硬性）
----------------
1. 必须由用户在 UI 里手动打开"学术实验模式"（`cfg.param("experiment_mode")` 为真）；
2. 必须接受分辨率 ≤ 640×360；
3. 8GB 卡上不得尝试 720p——社区优化后 720p 约需 12GB。

不满足任一条 → 抛 EngineUnavailable，由调度器沿链前进（→ propainter）。
这不是保守，而是实测：8GB 上跑 720p 扩散必定 OOM，
而扩散模型单次 OOM 往往连带把进程状态搞脏，不如提前拦住。

实现状态
--------
本文件是**接口占位**：`init()` 校验门槛与仓库存在性，
`process_clip()` 在仓库存在时调用外部推理脚本，否则抛 EngineUnavailable。
研究者把官方实现放到 external/DiffuEraser 后即可生效。
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import ClassVar, Sequence

import cv2
import numpy as np

from .base import EngineConfig, EngineOOM, EngineUnavailable, InpaintEngine
from .profiles import DIFFUERASER

_OOM_HINTS = ("out of memory", "cuda error", "alloc")


class DiffuEraserEngine(InpaintEngine):
    name: ClassVar[str] = "diffueraser"
    profile: ClassVar = DIFFUERASER
    fallback_chain: ClassVar[tuple[str, ...]] = ("propainter", "migan", "lama", "opencv")
    video_aware: ClassVar[bool] = True

    MAX_PIXELS = 640 * 360

    def __init__(self, config: EngineConfig | None = None):
        super().__init__(config)
        self._repo: Path | None = None

    # ---------------------------------------------------------------- #
    def _gate(self) -> None:
        """三道硬门槛，任一不满足直接拒绝。"""
        if not bool(self.cfg.param("experiment_mode", False)):
            raise EngineUnavailable(
                self.name, "未开启学术实验模式（DiffuEraser 默认禁用）"
            )
        w = int(self.cfg.param("width", 640))
        h = int(self.cfg.param("height", 360))
        if w * h > self.MAX_PIXELS:
            raise EngineUnavailable(
                self.name,
                f"分辨率 {w}×{h} 超过 8GB 安全上限（≤640×360）；请先降到 640×360",
            )
        if self.cfg.budget_gb and self.cfg.budget_gb < self.profile.min_vram_gb:
            raise EngineUnavailable(
                self.name,
                f"预算 {self.cfg.budget_gb:.1f}GB < 最低 {self.profile.min_vram_gb:.1f}GB",
            )

    def init(self) -> None:
        self._gate()

        repo = Path(
            self.cfg.param("repo_dir")
            or (Path(self.cfg.models_dir).parent / "external" / "DiffuEraser")
        )
        if not repo.is_dir():
            raise EngineUnavailable(
                self.name,
                f"未找到 {repo}；请按论文仓库说明放置实现后重试",
            )
        if getattr(sys, "frozen", False) and not self.cfg.param("python_exe"):
            raise EngineUnavailable(self.name, "打包版需 --python 指定外部解释器")

        # 扩散模型显存碎片极敏感，官方也建议开这个
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        self._repo = repo
        self._inited = True
        self._log(
            f"就绪（实验模式）| {int(self.cfg.param('width', 640))}×"
            f"{int(self.cfg.param('height', 360))} | steps={int(self.cfg.param('steps', 30))}"
        )

    # ---------------------------------------------------------------- #
    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        return self.process_clip(frames, masks)

    def process_clip(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        if self._repo is None:
            raise EngineUnavailable(self.name, "未 init()")
        if not frames:
            return []

        w = int(self.cfg.param("width", 640))
        h = int(self.cfg.param("height", 360))
        from ..config import make_temp_dir

        work = make_temp_dir("de_clip_", self.cfg.work_dir or None)
        try:
            src_dir = work / "frames"
            mask_dir = work / "masks"
            out_dir = work / "out"
            for d in (src_dir, mask_dir, out_dir):
                d.mkdir(parents=True, exist_ok=True)

            # 先降采样再推理：8GB 上这是硬约束，不是优化选项
            for i, (f, m) in enumerate(zip(frames, masks)):
                cv2.imwrite(
                    str(src_dir / f"{i:06d}.png"),
                    cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA),
                )
                cv2.imwrite(
                    str(mask_dir / f"{i:06d}.png"),
                    cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST),
                )

            script = self._repo / "inference_diffueraser.py"
            if not script.is_file():
                raise EngineUnavailable(self.name, f"未找到推理脚本 {script}")

            import subprocess

            cmd = [
                self.cfg.param("python_exe") or sys.executable,
                str(script),
                "--video", str(src_dir),
                "--mask", str(mask_dir),
                "--output", str(out_dir),
                "--steps", str(int(self.cfg.param("steps", 30))),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                text = (proc.stderr or "") + (proc.stdout or "")
                if any(h in text.lower() for h in _OOM_HINTS):
                    raise EngineOOM(self.name, 0, text[-2000:])
                raise EngineUnavailable(self.name, text[-2000:])

            files = sorted(glob.glob(str(out_dir / "**" / "*.png"), recursive=True))
            files = [f for f in files if Path(f).stem.isdigit()]
            if not files:
                raise EngineUnavailable(self.name, "后端未产出帧")

            out: list[np.ndarray] = []
            for i, frame in enumerate(frames):
                path = files[i] if i < len(files) else files[-1]
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is None:
                    out.append(frame)
                    continue
                # 上采样回原尺寸
                if img.shape[:2] != frame.shape[:2]:
                    img = cv2.resize(img, (frame.shape[1], frame.shape[0]))
                out.append(img)
            return out
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def cleanup(self) -> None:
        self._repo = None
        self._inited = False
