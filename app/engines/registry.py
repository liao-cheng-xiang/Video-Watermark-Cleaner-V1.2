"""Engine 注册表：**惰性**工厂。

为什么必须是惰性的
------------------
Windows 上同时加载 onnxruntime 的 CUDA provider 与 PyTorch 的 CUDA runtime，
会因为两者链接了不同版本的 cuDNN / cuBLAS 而出现只能二选一的情况。
更严重的是两者都会初始化 OpenMP 线程池，与 Qt 事件循环叠加后
会出现无异常栈的"假死"（这也是本架构坚持多进程隔离的直接原因）。

因此：
- 注册表里只存**字符串**模块路径 + 轻量画像；
- 真正的 `importlib.import_module` 发生在推理子进程内部；
- GUI / Service 进程查询画像时**不会**触发 torch / ort 的导入。

这条不变量由 `tests/test_architecture.py::test_registry_is_lazy` 守护。
"""

from __future__ import annotations

import importlib
from typing import Sequence

from .base import EngineConfig, InpaintEngine
from .profiles import (
    DECOUPLE,
    DIFFUERASER,
    ONNX_512,
    ONNX_LADDER,
    OPENCV,
    PROPAINTER,
    EngineSpec,
)

ENGINE_SPECS: dict[str, EngineSpec] = {
    "opencv": EngineSpec(
        name="opencv",
        module="app.engines.opencv_engine",
        cls="OpenCVInpaintEngine",
        profile=OPENCV,
        fallback_chain=(),                      # 兜底，无后继
    ),
    "migan": EngineSpec(
        name="migan",
        module="app.engines.migan_onnx",
        cls="MIGANOnnxEngine",
        profile=ONNX_512,
        fallback_chain=("lama", "opencv"),
        param_ladder=ONNX_LADDER,
        requires_model=True,
        model_key="migan.onnx",
    ),
    "lama": EngineSpec(
        name="lama",
        module="app.engines.lama_onnx",
        cls="LaMaOnnxEngine",
        profile=ONNX_512,
        fallback_chain=("migan", "opencv"),
        param_ladder=ONNX_LADDER,
        requires_model=True,
        model_key="lama_fp32.onnx",
    ),
    "propainter": EngineSpec(
        name="propainter",
        module="app.engines.propainter_engine",
        cls="ProPainterEngine",
        profile=PROPAINTER,
        fallback_chain=("migan", "lama", "opencv"),
        param_ladder=(
            dict(fp16=True, subvideo_length=50, neighbor_length=6, ref_stride=15, resize_ratio=1.0),
            dict(fp16=True, subvideo_length=40, neighbor_length=6, ref_stride=15, resize_ratio=1.0),
            dict(fp16=True, subvideo_length=40, neighbor_length=4, ref_stride=15, resize_ratio=1.0),
            dict(fp16=True, subvideo_length=40, neighbor_length=4, ref_stride=20, resize_ratio=1.0),
            dict(fp16=True, subvideo_length=40, neighbor_length=4, ref_stride=20, resize_ratio=0.5),
        ),
        requires_model=True,
        model_key="ProPainter.pth",
    ),
    "diffueraser": EngineSpec(
        name="diffueraser",
        module="app.engines.diffueraser_engine",
        cls="DiffuEraserEngine",
        profile=DIFFUERASER,
        fallback_chain=("propainter", "migan", "lama", "opencv"),
        param_ladder=(
            dict(width=640, height=360, steps=30, fp16=True),
            dict(width=512, height=288, steps=24, fp16=True),
            dict(width=512, height=288, steps=16, fp16=True),
        ),
        requires_model=True,
        model_key="diffueraser",
    ),
    "decouple_couple": EngineSpec(
        name="decouple_couple",
        module="app.engines.decouple_couple_engine",
        cls="DecoupleCoupleEngine",
        profile=DECOUPLE,
        fallback_chain=("migan", "lama", "opencv"),
        requires_model=True,
        model_key="decouple_couple",
    ),
}

#: 全局降级链（8GB 特化）。DiffuEraser 只在学术实验模式手动加入，故默认从 propainter 起。
DEFAULT_CHAIN_8GB: tuple[str, ...] = (
    "propainter",
    "migan",
    "lama",
    "opencv",
)

#: 学术实验模式（用户显式确认接受低分辨率）下的完整链
EXPERIMENT_CHAIN: tuple[str, ...] = ("diffueraser",) + DEFAULT_CHAIN_8GB


def get_spec(name: str) -> EngineSpec:
    try:
        return ENGINE_SPECS[name]
    except KeyError as exc:
        raise KeyError(f"未注册的 Engine：{name}；可选 {sorted(ENGINE_SPECS)}") from exc


def build_engine(name: str, config: EngineConfig | None = None) -> InpaintEngine:
    """在**当前进程**里实例化 Engine。

    只能由推理子进程调用。如果在 GUI 进程调用，会把它不该加载的运行时拉进来；
    上层应通过 WorkerManager 下发任务，而不是直接 build。
    """
    spec = get_spec(name)
    module = importlib.import_module(spec.module)
    cls = getattr(module, spec.cls)
    engine: InpaintEngine = cls(config or EngineConfig())
    return engine


def chain_from(name: str) -> tuple[str, ...]:
    """取以 name 开头的完整降级链（含自身）。"""
    spec = get_spec(name)
    return (name,) + tuple(spec.fallback_chain)


def validate_registry() -> list[str]:
    """静态自检：链必须收敛到 opencv，阶梯不能为空。返回问题列表。"""
    problems: list[str] = []
    for name, spec in ENGINE_SPECS.items():
        if not spec.param_ladder:
            problems.append(f"{name}: param_ladder 为空")
        if name == "opencv":
            continue
        chain = spec.fallback_chain
        if not chain:
            problems.append(f"{name}: 非兜底 Engine 必须有 fallback_chain")
        elif chain[-1] != "opencv":
            problems.append(f"{name}: fallback_chain 必须以 opencv 结尾，实际 {chain[-1]}")
        for nxt in chain:
            if nxt not in ENGINE_SPECS:
                problems.append(f"{name}: 链中 {nxt} 未注册")
    return problems


def profiles_summary() -> list[dict]:
    """给 GUI 用的画像摘要（不含任何重型 import）。"""
    return [
        {
            "name": s.name,
            "family": s.profile.family,
            "min_vram_gb": s.profile.min_vram_gb,
            "recommended_vram_gb": s.profile.recommended_vram_gb,
            "recommended_resolution": list(s.profile.recommended_resolution),
            "video_aware": s.profile.video_aware,
            "requires_model": s.requires_model,
            "fallback_chain": list(s.fallback_chain),
        }
        for s in ENGINE_SPECS.values()
    ]


__all__: Sequence[str] = (
    "ENGINE_SPECS",
    "DEFAULT_CHAIN_8GB",
    "EXPERIMENT_CHAIN",
    "EngineSpec",
    "build_engine",
    "chain_from",
    "get_spec",
    "profiles_summary",
    "validate_registry",
)
