"""ONNX Runtime session 工厂：provider 降级 + 显存上限。

设计要点
--------
1. **provider 顺序固定为 TRT > CUDA > DML > CPU**，但只保留本机
   `ort.get_available_providers()` 里真实存在的那些。写死不存在的 provider
   会让 ORT 在 session 创建时抛异常，而不是静默跳过。

2. **DirectML 与 CUDA 是编译期互斥的。**
   实测本机 `onnxruntime-gpu` 的 available providers 是
   `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`——
   没有 `DmlExecutionProvider`。原因是 DML 需要 `onnxruntime-directml`
   这个发行包，而它和 `onnxruntime-gpu` 装同一环境会互相覆盖 DLL。
   所以"无 CUDA 的 GPU 走 DML"这条路径需要**另一个安装包**，
   本项目通过 `configs/engines.yaml::ort_dml.enabled` 显式切换，
   启动时若请求 DML 但不可用，直接回落到 CPU 并记录结构化日志。

3. `gpu_mem_limit` 取预算的 70%：剩下 30% 留给 CUDA context、
   cuDNN 工作区、以及我们自己踩过的"碎片化导致二次分配失败"。

4. session **必须显式释放**（`release_all_sessions()`）。切换 Engine 时
   不释放旧 session，8GB 卡上第二个模型基本一定 OOM。
"""

from __future__ import annotations

import gc
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

#: 全局 session 缓存：key -> InferenceSession
_SESSIONS: dict[str, Any] = {}
_LOCK = threading.Lock()

PROVIDER_PRIORITY: tuple[str, ...] = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)


@dataclass(frozen=True)
class SessionPlan:
    """一次 session 创建的决定，便于写进结构化日志复现实验。"""

    model_path: str
    providers: tuple[str, ...]
    gpu_mem_limit: int
    arena_extend_strategy: str
    cudnn_conv_algo_search: str
    fp16: bool = False
    notes: str = ""


def available_providers() -> tuple[str, ...]:
    import onnxruntime as ort

    return tuple(ort.get_available_providers())


def _provider_lib_present(dll_name: str) -> bool:
    """provider DLL 是否真的在这个 onnxruntime 发行包里。

    `get_available_providers()` 只反映编译选项；lite 包会出现"名单里有 CUDA、
    包里没有 providers_cuda.dll"的组合，直接请求会先失败再回落（日志吓人）。
    """
    try:
        from pathlib import Path as _Path

        import onnxruntime as ort  # type: ignore

        pkg = _Path(ort.__file__).resolve().parent
        return (pkg / "capi" / dll_name).is_file() or (pkg / dll_name).is_file()
    except Exception:  # noqa: BLE001
        return False


def provider_plan(
    *,
    prefer: Iterable[str] | None = None,
    allow_dml: bool = True,
    allow_tensorrt: bool = False,
    available: Iterable[str] | None = None,
) -> tuple[tuple[str, ...], str]:
    """算出实际可用的 provider 列表，并返回一句人类可读的说明。"""
    have = set(available if available is not None else available_providers())
    wanted = list(prefer) if prefer else list(PROVIDER_PRIORITY)

    chosen: list[str] = []
    notes: list[str] = []
    for ep in wanted:
        if ep == "DmlExecutionProvider" and not allow_dml:
            notes.append("DML 被配置关闭")
            continue
        if ep == "TensorrtExecutionProvider" and not allow_tensorrt:
            notes.append("TensorRT 未启用（需显式开启，且要装 TensorRT 库）")
            continue
        if ep == "CUDAExecutionProvider" and not _provider_lib_present(
            "onnxruntime_providers_cuda.dll"
        ):
            notes.append("当前 onnxruntime 包里没有 CUDA provider DLL（lite/CPU 包）")
            continue
        if ep in have:
            chosen.append(ep)
        elif ep == "DmlExecutionProvider":
            notes.append("请求 DML 但当前 onnxruntime 不含该 provider（需 onnxruntime-directml 包）")
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    return tuple(chosen), "；".join(notes)


def build_plan(
    model_path: str | Path,
    *,
    budget_gb: float,
    fp16: bool = False,
    allow_dml: bool = True,
    allow_tensorrt: bool = False,
    vram_fraction: float = 0.70,
    prefer: Iterable[str] | None = None,
) -> SessionPlan:
    providers, notes = provider_plan(
        prefer=prefer, allow_dml=allow_dml, allow_tensorrt=allow_tensorrt
    )
    gpu_mem_limit = int(max(0.0, budget_gb * vram_fraction) * (1024**3))
    return SessionPlan(
        model_path=str(model_path),
        providers=providers,
        gpu_mem_limit=gpu_mem_limit,
        arena_extend_strategy="kSameAsRequested",
        cudnn_conv_algo_search="HEURISTIC",
        fp16=fp16,
        notes=notes,
    )


def _provider_options(plan: SessionPlan, cache_dir: Path | None) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for ep in plan.providers:
        if ep == "TensorrtExecutionProvider":
            opts: dict[str, Any] = {
                "device_id": 0,
                "trt_fp16_enable": plan.fp16,
                "trt_max_workspace_size": int(1.5 * (1024**3)),
                "trt_engine_cache_enable": True,
            }
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                opts["trt_engine_cache_path"] = str(cache_dir)
            out.append((ep, opts))
        elif ep == "CUDAExecutionProvider":
            out.append(
                (
                    ep,
                    {
                        "device_id": 0,
                        "gpu_mem_limit": plan.gpu_mem_limit,
                        "arena_extend_strategy": plan.arena_extend_strategy,
                        "cudnn_conv_algo_search": plan.cudnn_conv_algo_search,
                        # 复用默认流可减少一次显存往返；对逐帧小图收益明显
                        "do_copy_in_default_stream": True,
                    },
                )
            )
        elif ep == "DmlExecutionProvider":
            out.append((ep, {"device_id": 0}))
        else:  # CPU
            out.append((ep, {}))
    return out


def create_session(
    plan: SessionPlan,
    *,
    cache_key: str | None = None,
    cache_dir: str | Path | None = None,
    force_reload: bool = False,
):
    """创建（或复用）InferenceSession。"""
    import onnxruntime as ort

    key = cache_key or f"{plan.model_path}|{','.join(plan.providers)}|{plan.gpu_mem_limit}|{plan.fp16}"
    with _LOCK:
        if not force_reload and key in _SESSIONS:
            return _SESSIONS[key]

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        # 开启 mem pattern 会让 shape 固定的模型更快，但会多吃一份中间缓冲；
        # 8GB 卡上牺牲一点速度换显存更划算。
        so.enable_mem_pattern = False
        so.enable_cpu_mem_arena = True

        cdir = Path(cache_dir) if cache_dir else None
        sess = ort.InferenceSession(
            plan.model_path,
            sess_options=so,
            providers=_provider_options(plan, cdir),
        )
        _SESSIONS[key] = sess
        return sess


def release_session(key: str) -> None:
    with _LOCK:
        _SESSIONS.pop(key, None)
    gc.collect()


def release_all_sessions() -> None:
    """释放所有 session。切 Engine 前必须调用。"""
    with _LOCK:
        _SESSIONS.clear()
    gc.collect()
    _try_empty_cuda_cache()


def _try_empty_cuda_cache() -> None:
    """如果本进程恰好有 torch，顺手清一下缓存；没有则静默跳过。

    注意：这里**不导入** torch。ORT 进程不该为了清缓存把 PyTorch 拉进来。
    """
    import sys

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - 清理失败不影响主流程
            pass


def session_cache_size() -> int:
    return len(_SESSIONS)
