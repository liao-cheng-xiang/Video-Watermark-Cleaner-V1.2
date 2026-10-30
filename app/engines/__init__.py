"""Engine 层（可插拔的学术实验后端）。

**本包的 __init__ 刻意不 import 任何具体 Engine。**
导入具体 Engine 会把 onnxruntime / torch 拉进当前进程，而 GUI 进程
必须保持"零重型运行时"。需要实例化时请走 `registry.build_engine`，
并且只在推理子进程里调用。
"""

from __future__ import annotations

from .base import (
    EngineConfig,
    EngineError,
    EngineOOM,
    EngineUnavailable,
    InpaintEngine,
)
from .profiles import ResourceProfile
from .registry import (
    DEFAULT_CHAIN_8GB,
    ENGINE_SPECS,
    EXPERIMENT_CHAIN,
    EngineSpec,
    build_engine,
    chain_from,
    get_spec,
    profiles_summary,
    validate_registry,
)

__all__ = [
    "DEFAULT_CHAIN_8GB",
    "ENGINE_SPECS",
    "EXPERIMENT_CHAIN",
    "EngineConfig",
    "EngineError",
    "EngineOOM",
    "EngineSpec",
    "EngineUnavailable",
    "InpaintEngine",
    "ResourceProfile",
    "build_engine",
    "chain_from",
    "get_spec",
    "profiles_summary",
    "validate_registry",
]
