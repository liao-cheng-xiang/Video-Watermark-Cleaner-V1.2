"""Service 层：文件探测、硬件预检、选型决策、任务调度、配置。

依赖方向：Service -> Engine(契约) ，且**只依赖契约**。
Service 不得 import 具体 Engine 模块（必须经 registry 的惰性工厂）。
"""

from __future__ import annotations

from .config_loader import AppConfig, available_engines, load_config
from .hardware import (
    EnginePlan,
    VramReading,
    VramReport,
    detect_vram_budget_gb,
    preflight,
    select_engine_by_budget,
)
from .scheduler import (
    JobSpec,
    JobStats,
    LocalTransport,
    ProcessTransport,
    SchedulerConfig,
    TaskScheduler,
    engine_mode,
)

__all__ = [
    "AppConfig",
    "EnginePlan",
    "JobSpec",
    "JobStats",
    "LocalTransport",
    "ProcessTransport",
    "SchedulerConfig",
    "TaskScheduler",
    "VramReading",
    "VramReport",
    "available_engines",
    "detect_vram_budget_gb",
    "engine_mode",
    "load_config",
    "preflight",
    "select_engine_by_budget",
]
