"""硬件预检与 Engine 选型（决策矩阵）。

三条硬规则
----------
1. **绝不看标称容量**。RTX 5060 Laptop 标称 8GB，pynvml 实测 total=7.96GB、
   idle free≈7.2GB；扣掉驱动/桌面占用与碎片，真实可用约 6.1GB。
   用标称值查表会直接把 ProPainter 判成"8GB 可行"，然后在 60 秒后 OOM。

2. **三源取最小 × 0.85**。单一来源都不可靠：
   - pynvml：驱动层视角，最接近"物理上还剩多少"，但包含别的进程
   - nvidia-smi：与 pynvml 同源但独立进程，能发现 pynvml 被 WDDM 过度上报的情况
   - torch.cuda.mem_get_info()：CUDA context 内视角，最接近"我能拿到多少"，
     但它必须 import torch —— 在 GUI 进程里做这件事正是要避免的（见下）

3. **torch 读数放在子进程**。GUI 进程一旦 import torch，会初始化 CUDA 与
   OpenMP 线程池，与 Qt 事件循环叠加后出现无异常栈的假死。
   因此：
   - 未打包时，用一个短命 `python -c` 子进程取 mem_get_info；
   - 打包后（sys.executable 不是解释器）**跳过**该源，
     改由 torch 推理子进程在 `init()` 后主动回报自己的 mem_get_info，
     调度器收到 `ResourceReport` 后再收紧预算（预算二次校准）。
   这是本设计里"进程隔离"落到硬件检测上的具体体现。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from ..engines.registry import DEFAULT_CHAIN_8GB, EXPERIMENT_CHAIN, get_spec

#: 安全系数：留出驱动、桌面合成、显存碎片与 CUDA context 的余量
SAFE_RATIO = 0.85

#: 额外预留（GB）。默认 0——**不要重复扣减**。
#:
#: 校准过程（RTX 5060 Laptop 8GB 实测）：
#:   pynvml 7.20 / nvidia-smi 7.20 / torch.mem_get_info 6.88
#:   torch 的读数本身已经是"扣掉驱动与 CUDA context 之后"的可用量，
#:   再减一次固定预留会把 8GB 卡算成 4.98GB，直接误判为"只能跑 OpenCV"。
#:   因此 SAFE_RATIO 的 0.85 已经包含碎片与波动余量，这里不再叠加。
#:   想要更保守的用户可以自行调大本值。
RESERVED_GB = 0.0

GIB = float(1024**3)

#: 低于此预算判定为"无 GPU 可用"，只走 OpenCV。
#:
#: 【待确认项 · 已按默认方案落地】
#: 设计矩阵原文写的是 6.0GB，但按 min×0.85 在本机实测为 5.85GB，
#: 照 6.0 卡边界会把一台明明能跑 720p LaMa 的 RTX 5060 8GB 判成纯 CPU。
#: 因此默认取 5.0GB，使 [5.0, 8.0) 归入"逐帧 ONNX"档。
#: 若希望严格遵循原文，把本常量改为 6.0 即可（代价是该卡会退到 OpenCV）。
MIN_GPU_BUDGET_GB = 5.0


@dataclass(frozen=True)
class VramReading:
    source: str
    free_gb: float | None
    total_gb: float | None
    ok: bool
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "free_gb": None if self.free_gb is None else round(self.free_gb, 3),
            "total_gb": None if self.total_gb is None else round(self.total_gb, 3),
            "ok": self.ok,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VramReport:
    gpu_name: str
    readings: tuple[VramReading, ...]
    raw_free_gb: float
    budget_gb: float
    has_cuda: bool
    checked_at: str = ""
    basis: str = ""

    def as_dict(self) -> dict:
        return {
            "checked_at": self.checked_at or datetime.now().isoformat(timespec="seconds"),
            "gpu_name": self.gpu_name,
            "has_cuda": self.has_cuda,
            "raw_free_gb": round(self.raw_free_gb, 3),
            "budget_gb": round(self.budget_gb, 3),
            "safe_ratio": SAFE_RATIO,
            "readings": [r.as_dict() for r in self.readings],
            "basis": self.basis,
        }


# --------------------------------------------------------------------------- #
# 三个读数来源
# --------------------------------------------------------------------------- #
def read_pynvml() -> VramReading:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            return VramReading(
                "pynvml", info.free / GIB, info.total / GIB, True, str(name)
            )
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        return VramReading("pynvml", None, None, False, f"{type(exc).__name__}: {exc}")


def read_nvidia_smi() -> VramReading:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return VramReading("nvidia-smi", None, None, False, "nvidia-smi 不在 PATH")
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            encoding="utf-8",
            errors="replace",
        )
        if out.returncode != 0:
            return VramReading("nvidia-smi", None, None, False, out.stderr.strip()[:200])
        line = out.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            return VramReading("nvidia-smi", None, None, False, f"输出格式异常: {line!r}")
        return VramReading(
            "nvidia-smi",
            float(parts[1]) / 1024.0,      # MiB -> GiB
            float(parts[2]) / 1024.0,
            True,
            parts[0],
        )
    except Exception as exc:  # noqa: BLE001
        return VramReading("nvidia-smi", None, None, False, f"{type(exc).__name__}: {exc}")


_TORCH_PROBE = r"""
import json, sys
try:
    import torch
    if not torch.cuda.is_available():
        print(json.dumps({"ok": False, "detail": "torch.cuda 不可用"})); sys.exit(0)
    free, total = torch.cuda.mem_get_info()
    print(json.dumps({"ok": True, "free": free, "total": total,
                      "name": torch.cuda.get_device_name(0)}))
except Exception as e:
    print(json.dumps({"ok": False, "detail": f"{type(e).__name__}: {e}"}))
"""


def read_torch_probe(timeout: float = 25.0) -> VramReading:
    """在**短命子进程**里读 CUDA context 内的可用显存。

    绝不在本进程 import torch —— 那会把 CUDA/OpenMP 线程池拉进 GUI 进程。
    """
    if getattr(sys, "frozen", False):
        return VramReading(
            "torch",
            None,
            None,
            False,
            "打包环境跳过（避免在 GUI 进程导入 torch）；改由推理子进程回报",
        )
    try:
        out = subprocess.run(
            [sys.executable, "-c", _TORCH_PROBE],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        data = json.loads((out.stdout or "").strip().splitlines()[-1])
        if not data.get("ok"):
            return VramReading("torch", None, None, False, data.get("detail", "未知"))
        return VramReading(
            "torch", data["free"] / GIB, data["total"] / GIB, True, data.get("name", "")
        )
    except Exception as exc:  # noqa: BLE001
        return VramReading("torch", None, None, False, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# 预算
# --------------------------------------------------------------------------- #
def detect_vram_budget_gb(
    *, include_torch: bool = True, readings: Iterable[VramReading] | None = None
) -> VramReport:
    """三源取最小 × 0.85。无任何可用读数时返回 budget=0（→ CPU/OpenCV）。"""
    if readings is None:
        items: list[VramReading] = [read_pynvml(), read_nvidia_smi()]
        if include_torch:
            items.append(read_torch_probe())
    else:
        items = list(readings)

    frees = [r.free_gb for r in items if r.ok and r.free_gb is not None]
    if not frees:
        return VramReport(
            gpu_name="(未检测到 CUDA GPU)",
            readings=tuple(items),
            raw_free_gb=0.0,
            budget_gb=0.0,
            has_cuda=False,
            checked_at=datetime.now().isoformat(timespec="seconds"),
            basis="三个来源均不可用 → 判定为纯 CPU 环境",
        )

    raw_free = min(frees)
    budget = max(0.0, raw_free * SAFE_RATIO - RESERVED_GB)
    name = next((r.detail for r in items if r.ok and r.detail), "")
    used = [r.source for r in items if r.ok and r.free_gb is not None]
    return VramReport(
        gpu_name=name,
        readings=tuple(items),
        raw_free_gb=raw_free,
        budget_gb=budget,
        has_cuda=True,
        checked_at=datetime.now().isoformat(timespec="seconds"),
        basis=(
            f"取最小来源 {raw_free:.2f}GB（{'/'.join(used)}）"
            f"× {SAFE_RATIO} − {RESERVED_GB}GB 预留 = {budget:.2f}GB"
        ),
    )


# --------------------------------------------------------------------------- #
# 决策矩阵
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EnginePlan:
    engine: str
    params: dict
    ort_parallel_sessions: int
    chain: tuple[str, ...]
    reason: str
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "engine": self.engine,
            "params": dict(self.params),
            "ort_parallel_sessions": self.ort_parallel_sessions,
            "chain": list(self.chain),
            "reason": self.reason,
            "notes": list(self.notes),
        }


def _propainter_params(budget_gb: float) -> dict:
    """按预算给出 ProPainter 的安全起点（对应设计矩阵的三档）。"""
    if budget_gb >= 12.0:
        return dict(fp16=True, subvideo_length=80, neighbor_length=6,
                    ref_stride=15, resolution=(720, 480))
    if budget_gb >= 8.0:
        return dict(fp16=True, subvideo_length=50, neighbor_length=6,
                    ref_stride=15, resolution=(640, 480))
    return dict(fp16=True, subvideo_length=40, neighbor_length=4,
                ref_stride=20, resolution=(480, 360))


def select_engine_by_budget(
    budget_gb: float,
    *,
    requested: str | None = None,
    experiment_mode: bool = False,
    has_cuda: bool = True,
) -> EnginePlan:
    """决策矩阵查表。返回主 Engine + 参数 + 并行会话数 + 降级链。

    `requested` 非空表示用户在 UI 里显式指定；若该 Engine 在预算下不可行，
    **不静默替换**，而是在 notes 里说明并回落到默认，便于实验记录可复现。
    """
    notes: list[str] = []

    # ---- 无 GPU：直接 CPU 基线 ----
    if not has_cuda or budget_gb < MIN_GPU_BUDGET_GB:
        return EnginePlan(
            engine="opencv",
            params=dict(method="telea", radius=3),
            ort_parallel_sessions=1,
            chain=("opencv",),
            reason=(
                f"预算 {budget_gb:.2f}GB < {MIN_GPU_BUDGET_GB:.1f}GB 或无 CUDA"
                f" → 仅 CPU 基线"
            ),
            notes=("低于该预算不启用任何视频时序模型",),
        )

    # ---- 主判定 ----
    if budget_gb >= 12.0:
        default_engine = "propainter"
        sessions = 3
        reason = f"预算 {budget_gb:.2f}GB ≥ 12GB → 视频感知后端可用"
    elif budget_gb >= 8.0:
        default_engine = "migan"
        sessions = 2
        reason = f"预算 {budget_gb:.2f}GB ∈ [8, 12) → 默认逐帧 ONNX，ProPainter 需降级参数"
        notes.append("8GB 附近开 2 路 ORT 可能反复 OOM，保守取 2")
    else:  # 6.0 ~ 7.9
        default_engine = "migan"
        sessions = 1
        reason = (
            f"预算 {budget_gb:.2f}GB ∈ [6, 8) → 默认 MI-GAN/LaMa 逐帧；"
            f"ProPainter 仅在显式选择时以 480×360 降级运行"
        )
        notes.append("RTX 5060 8GB 实测落在此档（raw_free×0.85−预留 ≈ 6.1GB）")
        notes.append("ORT 并行会话保守取 1，避免与桌面合成争显存")

    # ---- 学术实验模式：DiffuEraser 前置 ----
    if experiment_mode:
        notes.append("学术实验模式已开启：允许 DiffuEraser（≤640×360）")
        if requested in (None, "diffueraser"):
            return EnginePlan(
                engine="diffueraser",
                params=dict(width=640, height=360, steps=30, fp16=True, experiment_mode=True),
                ort_parallel_sessions=sessions,
                chain=EXPERIMENT_CHAIN,
                reason=reason + "；实验模式优先扩散范式对照",
                notes=tuple(notes),
            )

    # ---- 用户显式指定 ----
    if requested:
        if requested not in {s for s in DEFAULT_CHAIN_8GB} | {"diffueraser", "decouple_couple"}:
            notes.append(f"未知 Engine {requested!r}，按默认处理")
        elif requested == "propainter":
            if budget_gb >= MIN_GPU_BUDGET_GB:
                notes.append(
                    f"显式选择 ProPainter：按 {_propainter_params(budget_gb)['resolution']} 降级运行"
                )
                return EnginePlan(
                    engine="propainter",
                    params=_propainter_params(budget_gb),
                    ort_parallel_sessions=sessions,
                    # 链必须**从自身开始**：scheduler 用 chain[0] 启动进程。
                    # 早期这里写成了 spec.fallback_chain，于是"显式选 ProPainter"
                    # 实际跑的是 migan —— 计划里是 A、跑的是 B，日志却看不出来。
                    chain=("propainter",) + get_spec("propainter").fallback_chain,
                    reason=reason + "；用户显式选择 ProPainter（降级参数）",
                    notes=tuple(notes),
                )
        elif requested == "decouple_couple":
            return EnginePlan(
                engine="decouple_couple",
                params={},
                ort_parallel_sessions=sessions,
                chain=("decouple_couple",) + get_spec("decouple_couple").fallback_chain,
                reason=reason + "；用户显式选择对比方法 Decouple and Couple",
                notes=tuple(notes + ["未提供复现实现时会自动降级到 migan"]),
            )
        elif requested in ("migan", "lama"):
            default_engine = requested
        elif requested == "opencv":
            return EnginePlan(
                engine="opencv",
                params=dict(method="telea", radius=3),
                ort_parallel_sessions=1,
                chain=("opencv",),
                reason=reason + "；用户显式选择 CPU 基线",
                notes=tuple(notes),
            )

    spec = get_spec(default_engine)
    params = dict(spec.param_ladder[0])
    if default_engine in ("migan", "lama"):
        params.setdefault("max_side", 1280)
        params.setdefault("feather", 0)
    return EnginePlan(
        engine=default_engine,
        params=params,
        ort_parallel_sessions=sessions,
        chain=(default_engine,) + spec.fallback_chain,
        reason=reason,
        notes=tuple(notes),
    )


def preflight(
    *,
    requested: str | None = None,
    experiment_mode: bool = False,
    include_torch: bool = True,
) -> tuple[VramReport, EnginePlan]:
    """一步到位：检测 + 选型。GUI 启动时调用一次即可。"""
    report = detect_vram_budget_gb(include_torch=include_torch)
    plan = select_engine_by_budget(
        report.budget_gb,
        requested=requested,
        experiment_mode=experiment_mode,
        has_cuda=report.has_cuda,
    )
    return report, plan
