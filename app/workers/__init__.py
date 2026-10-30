"""Worker 层：推理子进程入口与消息协议。

本包的模块会被**子进程**导入，因此任何模块顶层都不得 import
onnxruntime / torch（运行时按 mode 在函数内加载）。
"""

from __future__ import annotations

from .protocol import (
    CancelJob,
    Cancelled,
    Done,
    EngineReady,
    ErrorMsg,
    FrameBatch,
    FrameDone,
    FromWorker,
    OOMEvent,
    Progress,
    ResourceReport,
    Shutdown,
    StartEngine,
    SubVideo,
    ToWorker,
    is_oom_message,
    split_subvideos,
    verify_split,
)

__all__ = [
    "CancelJob",
    "Cancelled",
    "Done",
    "EngineReady",
    "ErrorMsg",
    "FrameBatch",
    "FrameDone",
    "FromWorker",
    "OOMEvent",
    "Progress",
    "ResourceReport",
    "Shutdown",
    "StartEngine",
    "SubVideo",
    "ToWorker",
    "is_oom_message",
    "split_subvideos",
    "verify_split",
]
