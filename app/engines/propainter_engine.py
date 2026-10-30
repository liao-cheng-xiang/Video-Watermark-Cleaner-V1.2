"""ProPainter Engine：视频感知学术基线（PyTorch，子进程推理）。

关键工程事实（都来自实测）
--------------------------
1. **720p 在 8GB 上不可行**：1280×720/50 帧/FP16 约需 19GB。
   8GB 的安全起点是 640×480 / FP16 / subvideo=50（约 6GB）。
   因此默认 ladder 的第一级就带 resize_ratio=1.0 但由上游先把帧缩到 640×480；
   阶梯的后几级进一步降到 0.5。

2. **OOM 发生在子进程里**。ProPainter 是外部仓库，我们用 subprocess 调它，
   所以 CUDA OOM 不会以 Python 异常出现在本进程——它表现为
   推理脚本非零退出并在 stderr 里留下 "CUDA out of memory"。
   本 Engine 必须去匹配这段文本，才能把失败翻译成 EngineOOM 交给调度器。
   若只按"子进程退出码非零"处理，就会被误判成 EngineUnavailable 而直接跳引擎，
   白白丢掉"先收缩参数"这一级降级。

3. 帧以目录形式交接（ProPainter 的 CLI 只吃目录），
   因此 process_clip 会写临时帧、调用、再读回；工作目录由调度器给出并负责清理。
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

from ..core.inpainter import ProPainterBackend
from .base import EngineConfig, EngineOOM, EngineUnavailable, InpaintEngine
from .profiles import PROPAINTER

_OOM_HINTS = ("out of memory", "cuda error", "cublas_status_alloc_failed", "cudnn_status_alloc_failed")


class ProPainterEngine(InpaintEngine):
    name: ClassVar[str] = "propainter"
    profile: ClassVar = PROPAINTER
    fallback_chain: ClassVar[tuple[str, ...]] = ("migan", "lama", "opencv")
    video_aware: ClassVar[bool] = True

    def __init__(self, config: EngineConfig | None = None):
        super().__init__(config)
        self._backend: ProPainterBackend | None = None

    # ---------------------------------------------------------------- #
    def _cli_args(self) -> list[str]:
        """把当前 param ladder 翻译成 ProPainter 的 CLI 参数。"""
        p = self.cfg.params
        args = ["--subvideo_length", str(int(p.get("subvideo_length", 50)))]
        args += ["--neighbor_length", str(int(p.get("neighbor_length", 6)))]
        args += ["--ref_stride", str(int(p.get("ref_stride", 15)))]
        ratio = float(p.get("resize_ratio", 1.0))
        if ratio < 0.999:
            args += ["--resize_ratio", f"{ratio:g}"]
        return args

    def init(self) -> None:
        repo = Path(self.cfg.param("repo_dir") or (Path(self.cfg.models_dir).parent / "external" / "ProPainter"))
        script = repo / "inference_propainter.py"
        if not script.is_file():
            raise EngineUnavailable(
                self.name,
                f"未找到 {script}；请 git clone https://github.com/sczhou/ProPainter "
                f"到 external/ProPainter 并下载权重",
            )

        python_exe = self.cfg.param("python_exe")
        if getattr(sys, "frozen", False) and not python_exe:
            raise EngineUnavailable(
                self.name,
                "打包后的程序里 sys.executable 不是 Python 解释器；"
                "请用 --python 指定一个装好 torch 的解释器，或从源码运行",
            )

        # 扩散/视频模型的显存碎片缓解；对 ProPainter 同样有效
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        self._backend = ProPainterBackend(
            repo,
            python_exe=python_exe,
            extra_args=self._cli_args(),
            log=self._log,
        )
        self._inited = True
        self._log(f"就绪 | {' '.join(self._cli_args()) or '(默认参数)'}")

    # ---------------------------------------------------------------- #
    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        """逐帧接口：视频感知后端不支持，直接转成一块处理。"""
        return self.process_clip(frames, masks)

    def process_clip(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        if self._backend is None:
            raise EngineUnavailable(self.name, "未 init()")
        if not frames:
            return []

        from ..config import make_temp_dir

        work = make_temp_dir("pp_clip_", self.cfg.work_dir or None)
        try:
            frames_dir = work / "frames"
            masks_dir = work / "masks"
            out_dir = work / "out"
            for d in (frames_dir, masks_dir, out_dir):
                d.mkdir(parents=True, exist_ok=True)

            for i, (f, m) in enumerate(zip(frames, masks)):
                cv2.imwrite(str(frames_dir / f"{i:06d}.png"), f)
                cv2.imwrite(str(masks_dir / f"{i:06d}.png"), m)

            try:
                result_dir = self._backend.process_clip(
                    frames_dir, masks_dir, out_dir, fp16=bool(self.cfg.param("fp16", True))
                )
            except Exception as exc:  # noqa: BLE001
                # 子进程 OOM 只会出现在异常文本里，必须匹配才能正确降级
                text = str(exc).lower()
                if any(h in text for h in _OOM_HINTS):
                    raise EngineOOM(self.name, 0, str(exc)) from exc
                raise EngineUnavailable(self.name, str(exc)) from exc

            files = sorted(glob.glob(str(Path(result_dir) / "**" / "*.png"), recursive=True))
            files = [f for f in files if Path(f).stem.isdigit()]
            if not files:
                raise EngineUnavailable(self.name, f"后端未产出帧：{result_dir}")

            out: list[np.ndarray] = []
            for i, frame in enumerate(frames):
                path = files[i] if i < len(files) else files[-1]
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is None:
                    out.append(frame)
                    continue
                if img.shape[:2] != frame.shape[:2]:
                    img = cv2.resize(img, (frame.shape[1], frame.shape[0]))
                out.append(img)
            return out
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def cleanup(self) -> None:
        self._backend = None
        self._inited = False
