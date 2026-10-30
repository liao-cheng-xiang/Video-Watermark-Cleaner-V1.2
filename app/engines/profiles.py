"""Engine 资源画像（唯一真源）。

设计要点
--------
1. 这些画像**必须**能在没有导入 torch / onnxruntime 的进程里读取。
   因此本模块只依赖标准库——GUI 进程要查"某个 Engine 需要多少显存"时，
   导入本模块即可，不会把重型运行时拖进 GUI 进程（正是要避免的 DLL/OpenMP 冲突）。

2. 显存数字来自实测，不是标称。RTX 5060 Laptop 标称 8GB，
   pynvml 实测 total=7.96GB / idle free≈7.2GB，预算还要再打 0.85 折。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Family = Literal["cpu", "ort", "torch"]


@dataclass(frozen=True)
class ResourceProfile:
    """一个 Engine 的资源需求画像。"""

    min_vram_gb: float
    """能启动的最低可用显存（低于此值不应选中）。"""

    recommended_vram_gb: float
    """推荐显存（达到后可用推荐参数）。"""

    min_resolution: tuple[int, int]
    """能出的最低分辨率 (w, h)。"""

    recommended_resolution: tuple[int, int]
    recommended_fp16: bool
    recommended_subvideo_length: int = 0
    """视频感知后端的分块长度；逐帧后端为 0。"""

    family: Family = "cpu"
    video_aware: bool = False
    notes: str = ""

    def fits(self, budget_gb: float) -> bool:
        return budget_gb >= self.min_vram_gb

    def comfortable(self, budget_gb: float) -> bool:
        return budget_gb >= self.recommended_vram_gb


@dataclass(frozen=True)
class EngineSpec:
    """注册表里的一条 Engine 记录。

    只包含**字符串**模块路径，不做 import——真正的 import 发生在
    推理子进程里（见 registry.build_engine）。这样才能保证
    "ORT 与 PyTorch 永不同进程"。
    """

    name: str
    module: str
    cls: str
    profile: ResourceProfile
    fallback_chain: tuple[str, ...] = ()
    """本 Engine 放弃后依次尝试的后继，最后的兜底必须是 opencv。"""

    param_ladder: tuple[dict, ...] = ({},)
    """参数阶梯：从**最苛刻**到**最省**。OOM 时依次前进，用尽则换 Engine。

    空 dict 表示该 Engine 没有可收缩参数（如 OpenCV）。
    """

    requires_model: bool = False
    model_key: str = ""
    """models/ 目录下的期望文件名；requires_model=True 时用于预检。"""


# --------------------------------------------------------------------------- #
# 画像常量：数字均有实测依据，改动前请同步更新 docs/ARCHITECTURE.md 的表格
# --------------------------------------------------------------------------- #
OPENCV = ResourceProfile(
    min_vram_gb=0.0,
    recommended_vram_gb=0.0,
    min_resolution=(16, 16),
    recommended_resolution=(3840, 2160),
    recommended_fp16=False,
    family="cpu",
    notes="纯 CPU，始终可用；最终兜底。",
)

# MI-GAN / LaMa 同属 512 级别 ONNX 逐帧模型，资源画像一致
ONNX_512 = ResourceProfile(
    min_vram_gb=2.0,
    recommended_vram_gb=4.0,
    min_resolution=(256, 256),
    recommended_resolution=(1280, 720),
    recommended_fp16=False,
    family="ort",
    notes="512×512 固定输入，按 ROI 裁切推理；720p 逐帧显存充裕。",
)

PROPAINTER = ResourceProfile(
    min_vram_gb=6.0,
    recommended_vram_gb=19.0,
    min_resolution=(480, 360),
    recommended_resolution=(1280, 720),
    recommended_fp16=True,
    recommended_subvideo_length=50,
    family="torch",
    video_aware=True,
    notes=(
        "实测：1280×720/50帧/FP16 ≈19GB（8GB 不可行）；"
        "720×480/50帧/FP16 ≈7GB（8GB 边缘）；640×480/50帧/FP16 ≈6GB（8GB 安全）。"
    ),
)

DIFFUERASER = ResourceProfile(
    min_vram_gb=8.0,
    recommended_vram_gb=12.0,
    min_resolution=(512, 288),
    recommended_resolution=(640, 360),
    recommended_fp16=True,
    recommended_subvideo_length=24,
    family="torch",
    video_aware=True,
    notes=(
        "扩散范式对照。1280×720 社区优化后约需 12GB；8GB 必须压到 640×360 以下，"
        "且仅在学术实验模式手动开启。"
    ),
)

DECOUPLE = ResourceProfile(
    min_vram_gb=8.0,
    recommended_vram_gb=16.0,
    min_resolution=(512, 288),
    recommended_resolution=(1280, 720),
    recommended_fp16=True,
    recommended_subvideo_length=0,
    family="torch",
    video_aware=False,
    notes="占位/复现接口。研究者放入官方实现后可替换 process()。",
)


# --------------------------------------------------------------------------- #
# 参数阶梯
# --------------------------------------------------------------------------- #
def _propainter_ladder() -> tuple[dict, ...]:
    """ProPainter 的 OOM 收缩顺序（严格按设计文档的四步 + 最后一步换 Engine）。

    每一步只动一个维度，便于在日志里归因"是哪一项省下了显存"。
    """
    base = dict(fp16=True, subvideo_length=50, neighbor_length=6, ref_stride=15, resize_ratio=1.0)
    step1 = {**base, "subvideo_length": 40}
    step2 = {**step1, "neighbor_length": 4}
    step3 = {**step2, "ref_stride": 20}
    step4 = {**step3, "resize_ratio": 0.5}
    return (base, step1, step2, step3, step4)


def _diffueraser_ladder() -> tuple[dict, ...]:
    return (
        dict(width=640, height=360, steps=30, fp16=True),
        dict(width=512, height=288, steps=24, fp16=True),
        dict(width=512, height=288, steps=16, fp16=True),
    )


ONNX_LADDER: tuple[dict, ...] = (
    dict(tile=512, fp16=False),
    dict(tile=384, fp16=False),
)
