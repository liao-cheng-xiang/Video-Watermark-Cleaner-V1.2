"""配置加载：engines.yaml → Engine 参数 / 降级链 / 硬件阈值覆盖。

设计原则
--------
- **YAML 只做覆盖，不做定义**。Engine 的 resource_profile 以
  `app/engines/profiles.py` 里的实测数字为唯一真源；
  YAML 负责"在本机上调成什么参数"（实验可复现的部分）。
- 读不到 YAML 也能跑（走代码默认值），避免打包后路径问题导致启动失败。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _default_paths() -> tuple[Path, ...]:
    """按优先级列出 engines.yaml 的候选位置。

    1. 当前工作目录的 configs\\（源码运行、或用户在自己的目录里做实验）
    2. 程序目录的 configs\\（exe 同级，**不重新打包就能改参数**）
    3. 打包解包目录的 configs\\（build.spec 随包收集的那份）
    """
    from ..config import app_root, bundle_root

    candidates: list[Path] = [Path("configs/engines.yaml")]
    for base in (app_root(), bundle_root()):
        p = base / "configs" / "engines.yaml"
        if p not in candidates:
            candidates.append(p)
    return tuple(candidates)


DEFAULT_CONFIG_PATHS = _default_paths()


@dataclass
class AppConfig:
    raw: dict[str, Any] = field(default_factory=dict)
    path: str = ""

    # ---------------------------------------------------------------- #
    def engine_params(self, name: str) -> dict[str, Any]:
        return dict(
            ((self.raw.get("engines") or {}).get(name) or {}).get("params") or {}
        )

    def engine_enabled(self, name: str) -> bool:
        node = (self.raw.get("engines") or {}).get(name) or {}
        return bool(node.get("enabled", True))

    def merged_params(self, name: str, ladder0: dict[str, Any]) -> dict[str, Any]:
        """ladder 第一级 + YAML 覆盖。YAML 优先级更高，便于做实验对照。"""
        merged = dict(ladder0)
        merged.update(self.engine_params(name))
        return merged

    # ---------------------------------------------------------------- #
    @property
    def chain(self) -> tuple[str, ...]:
        node = self.raw.get("fallback_chain") or {}
        seq = node.get("order") or []
        return tuple(str(x) for x in seq)

    @property
    def experiment_mode(self) -> bool:
        return bool((self.raw.get("academic") or {}).get("experiment_mode", False))

    @property
    def safe_ratio(self) -> float:
        return float((self.raw.get("hardware") or {}).get("safe_ratio", 0.85))

    @property
    def reserved_gb(self) -> float:
        return float((self.raw.get("hardware") or {}).get("reserved_gb", 0.8))


def load_config(path: str | Path | None = None) -> AppConfig:
    """加载配置；任何失败都退化为空配置（代码默认值）。"""
    candidates = [Path(path)] if path else list(DEFAULT_CONFIG_PATHS)
    for p in candidates:
        try:
            if not p.is_file():
                continue
            import yaml  # 局部导入：没有 pyyaml 时仍能跑默认配置

            with open(p, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            if not isinstance(data, dict):
                continue
            return AppConfig(raw=data, path=str(p))
        except Exception:  # noqa: BLE001 - 配置问题不应阻止启动
            continue
    return AppConfig(raw={}, path="")


def available_engines(cfg: AppConfig) -> list[str]:
    from ..engines.registry import ENGINE_SPECS

    names = [n for n in ENGINE_SPECS if cfg.engine_enabled(n)]
    order = list(cfg.chain)
    if order:
        names.sort(key=lambda n: order.index(n) if n in order else len(order))
    return names
