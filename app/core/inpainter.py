"""修复算法后端（Inpainter）。

三种后端统一实现 BaseInpainter.inpaint(frame, mask) -> frame：

- OpenCVInpainter   : cv2.inpaint（TELEA / NS），纯 CPU，速度最快，适合简单背景
- LamaOnnxInpainter : LaMa 大遮罩修复模型，ONNX Runtime 推理，支持 GPU
- ProPainterBackend : 视频级修复（clip 类型），通过外部仓库子进程调用

所有后端都遵循一条铁律：**遮罩外像素原样保留**，保证非水印区域画质零损失。
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from .mask import mask_bbox, soft_mask

# --------------------------------------------------------------------------- #
# 推理设备探测
# --------------------------------------------------------------------------- #
_GPU_CACHE: dict[str, object] = {}


_CUDA_DLLS_READY = False


def ensure_cuda_dlls(log: Optional[Callable[[str], None]] = None) -> list[str]:
    """把 pip 安装的 NVIDIA CUDA 运行库目录加入 DLL 搜索路径（仅 Windows）。

    背景：`pip install onnxruntime-gpu` 只装了 ORT 本身，CUDA/cuDNN 需要另外
    安装。而 `pip install nvidia-cudnn-cu13 nvidia-cublas-cu13` 会把 DLL 放到
    `site-packages/nvidia/<组件>/bin[/x86_64]/`，这个路径**不在**系统 PATH 里，
    于是 ORT 加载 CUDAExecutionProvider 失败，然后**静默回退到 CPU**——
    用户只会觉得"GPU 版怎么这么慢"，完全看不出原因。

    这里主动把这些目录加进 DLL 搜索路径，让 pip 装的 CUDA 开箱即用。
    返回实际加入的目录列表（便于日志与排查）。
    """
    global _CUDA_DLLS_READY
    if _CUDA_DLLS_READY or os.name != "nt":
        return []
    _CUDA_DLLS_READY = True

    import glob
    import site

    roots: list[str] = []

    # 1) 源码运行：pip 安装的 nvidia-* 包
    try:
        pkgs = {*site.getsitepackages(), site.getusersitepackages()}
    except (AttributeError, OSError):
        pkgs = set()
    try:
        import sysconfig

        pkgs.add(sysconfig.get_paths()["purelib"])
    except (KeyError, OSError):
        pass
    for sp in pkgs:
        cand = Path(sp) / "nvidia"
        if cand.is_dir():
            roots.append(str(cand))

    # 2) 打包运行：exe 同级 / _MEIPASS 下的 nvidia 或 cuda 目录
    #    （build.spec 的 WITH_CUDA 会把 CUDA 运行库放到这些位置）
    if getattr(sys, "frozen", False):
        bases = [Path(sys.executable).resolve().parent]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bases.append(Path(meipass))
        for base in bases:
            for sub in ("nvidia", "cuda", "_internal/nvidia", "_internal/cuda"):
                cand = base / sub
                if cand.is_dir():
                    roots.append(str(cand))

    added: list[str] = []
    for root in dict.fromkeys(roots):
        for dll in glob.glob(os.path.join(root, "**", "*.dll"), recursive=True):
            d = os.path.dirname(dll)
            if d in added:
                continue
            try:
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                added.append(d)
            except OSError:
                continue
    if added and log:
        log(f"[GPU] 已加入 {len(added)} 个 CUDA 运行库目录")
    return added


def onnx_available_providers() -> list[str]:
    """返回 ONNX Runtime 可用的执行提供者列表（未安装则空）。"""
    if "ort_providers" in _GPU_CACHE:
        return _GPU_CACHE["ort_providers"]  # type: ignore[return-value]
    providers: list[str] = []
    try:
        ensure_cuda_dlls()          # 先让 pip 装的 CUDA 运行库可见，否则会误判为"无 GPU"
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        providers = []
    _GPU_CACHE["ort_providers"] = providers
    return providers


def provider_dll_present(dll_name: str) -> bool:
    """provider 的 DLL 是否真的在**这个 onnxruntime 发行包**里。

    为什么不能只看 `get_available_providers()`
    -------------------------------------------
    它反映的是**编译时**启用了哪些 EP，不反映发行包里有没有对应的 provider DLL。
    lite 包（WITH_CUDA=0）正是"名单里有 CUDA、包里没有 providers_cuda.dll"：
    一旦请求 CUDA，ORT 会先加载失败、打一条 EP Error，再回落到 CPU。功能没坏，
    但用户会以为坏了，而且多花一次失败初始化的时间。
    """
    try:
        from pathlib import Path as _Path

        import onnxruntime as ort  # type: ignore

        pkg = _Path(ort.__file__).resolve().parent
        return (pkg / "capi" / dll_name).is_file() or (pkg / dll_name).is_file()
    except Exception:  # noqa: BLE001
        return False


def tensorrt_available() -> bool:
    """TensorRT 是否**真的能加载**（而不只是"在名单里"）。

    为什么不能只看 `get_available_providers()`
    -------------------------------------------
    `onnxruntime-gpu` 的构建里**总是**列出 `TensorrtExecutionProvider`，
    但创建 session 时若找不到 `nvinfer*.dll`，ORT 会打印

        EP Error ... Please install TensorRT libraries ...

    然后把整个 provider 列表回退，再重试一次。现象是：每次启动都多一次失败的
    session 初始化、日志里一条吓人的报错，然后才落到 CUDA——功能没坏，但
    用户会以为 GPU 出问题了，而且白等一两秒。

    所以判据改成"底层库能不能加载"，而不是"名单里有没有"。
    结果缓存，避免每帧都试一次。
    """
    if "trt_ok" in _GPU_CACHE:
        return bool(_GPU_CACHE["trt_ok"])

    ok = False
    try:
        ensure_cuda_dlls()
        import ctypes
        import os
        import sys
        from pathlib import Path as _Path

        dirs: list[str] = []
        try:
            import nvidia  # type: ignore

            base = _Path(list(nvidia.__path__)[0])
            dirs += [str(p) for p in base.glob("tensorrt*/bin")]
            dirs += [str(p) for p in base.glob("cudnn/bin")]
        except Exception:  # noqa: BLE001 - 没装 pip 版运行库时走系统 PATH
            pass

        handles = []
        for d in dirs:
            try:
                handles.append(os.add_dll_directory(d))  # type: ignore[attr-defined]
            except (OSError, AttributeError):
                pass
        try:
            loader = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
            for name in ("nvinfer_10.dll", "nvinfer.dll", "libnvinfer.so"):
                try:
                    loader(name)
                    ok = True
                    break
                except OSError:
                    continue
        finally:
            for h in handles:
                try:
                    h.close()
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        ok = False

    _GPU_CACHE["trt_ok"] = ok
    return ok


def pick_onnx_providers(prefer_gpu: bool = True) -> list[str]:
    """按 GPU 优先顺序返回 provider 列表，无 GPU 时自动降级到 CPU。

    TensorRT 只在**库确实存在**时才排到第一位：否则 ORT 会先失败一次再回退，
    每次都要多花一次 session 初始化的时间，还会在日志里刷 EP Error。
    """
    available = list(onnx_available_providers())
    if not available:
        return []
    # 包里没有 provider DLL 时，即便名单里有也不该请求（见 provider_dll_present）
    if "CUDAExecutionProvider" in available and not provider_dll_present(
        "onnxruntime_providers_cuda.dll"
    ):
        available.remove("CUDAExecutionProvider")
    order = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "DmlExecutionProvider",   # Windows DirectML，AMD/Intel 核显也能用
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    if "TensorrtExecutionProvider" in order and not tensorrt_available():
        order.remove("TensorrtExecutionProvider")
    if not prefer_gpu:
        order = ["CPUExecutionProvider"] + [p for p in order if p != "CPUExecutionProvider"]
    picked = [p for p in order if p in available]
    if "CPUExecutionProvider" not in picked and "CPUExecutionProvider" in available:
        picked.append("CPUExecutionProvider")
    return picked or available


def opencv_cuda_available() -> bool:
    """标准 pip wheel 的 OpenCV 不含 CUDA，这里只做能力探测。"""
    try:
        return bool(hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0)
    except Exception:  # noqa: BLE001
        return False


def gpu_report() -> str:
    """生成一段人类可读的加速能力报告（启动时写日志用）。"""
    lines = []
    ort = onnx_available_providers()
    lines.append("ONNX Runtime : " + (", ".join(ort) if ort else "未安装（高质量模式不可用）"))
    lines.append(
        "CUDA(ORT)    : "
        + (
            "可用"
            if "CUDAExecutionProvider" in ort
            and provider_dll_present("onnxruntime_providers_cuda.dll")
            else "不可用（当前包未带 CUDA provider）"
        )
    )
    lines.append("OpenCV CUDA  : " + ("可用" if opencv_cuda_available() else "不可用（pip wheel 默认无 CUDA）"))

    try:
        from .ffmpeg_tools import available_encoders

        encs = available_encoders()
        hw = [e for e in ("h264_nvenc", "hevc_nvenc", "h264_qsv", "h264_amf") if e in encs]
        lines.append("硬件编码器   : " + (", ".join(hw) if hw else "无（将使用 libx264 CPU 编码）"))
    except Exception:  # noqa: BLE001
        lines.append("硬件编码器   : 探测失败")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 无缝融合：消除"遮罩形状的补丁感"
# --------------------------------------------------------------------------- #
def match_surroundings(
    pred: np.ndarray,
    original: np.ndarray,
    mask: np.ndarray,
    *,
    ring: int = 4,
    sigma: float = 6.0,
) -> np.ndarray:
    """让修复区域无缝融进背景：对齐色阶，消除"补丁感 / 阴影轮廓"。

    为什么必须做这一步
    ------------------
    inpaint（无论 OpenCV 还是 LaMa）只保证遮罩**内部**被填满，
    **不保证填出来的亮度跟周围一致**。实测某些帧：

        遮罩外圈均值 1.0，遮罩内均值 25.2  → 差 24 个灰阶
        在近黑背景上，这就是一块水印形状的灰斑

    更难的一种情况（本函数重点解决）：水印横跨一条**真实边缘**——
    上方纯黑（亮度 2），下方明亮物体（亮度 89）。填充把两边平均，
    填出一整片**均匀的灰**（LaMa 实测整块都是 ~17），完全不跟随边缘走向。
    纯黑背景上那一圈灰，就是肉眼可见的"水印轮廓"。

    做法（泊松融合的轻量近似）
    --------------------------
    1. 用 OpenCV 的 Navier-Stokes 填充算一个"调和参考"：它擅长跟随边界梯度，
       会给出"上黑下亮"的正确趋势，代价是纹理糊；
    2. 差值 = 参考 − 我们的填充结果，**重度高斯模糊**只留低频（趋势）；
    3. 把低频修正加回填充结果 —— 保留 AI 的纹理细节，同时强迫色阶跟随背景。

    这比"全局加一个常数偏移"强得多：常数偏移在背景有明暗结构时无能为力，
    外圈被附近亮物污染时甚至会算反方向（实测某暗帧只算出 +0.6，等于没修）。
    """
    if mask is None or not mask.any():
        return pred

    sel = mask > 0
    m8 = sel.astype(np.uint8)

    # 首选：低频调和修正
    try:
        hint = cv2.inpaint(original, m8, 5, cv2.INPAINT_NS)
        corr = hint.astype(np.float32) - pred.astype(np.float32)

        # 归一化卷积：只在**遮罩内**做平滑。
        # 直接 GaussianBlur(corr) 会把遮罩外的 0 混进来，导致靠近边界的修正
        # 被削弱（实测边界落差只从 60 降到 23.5），于是遮罩轮廓上会多出一圈
        # 软边框——等于把"灰斑"换成了"灰框"。
        # 除以模糊后的遮罩权重，就能在边缘保持全额修正、内部依旧平滑。
        w = sel.astype(np.float32)
        num = cv2.GaussianBlur(corr * w[..., None], (0, 0), max(1.0, float(sigma)))
        den = cv2.GaussianBlur(w, (0, 0), max(1.0, float(sigma)))
        corr = num / np.maximum(den, 1e-3)[..., None]

        out = pred.copy()
        out[sel] = np.clip(pred[sel].astype(np.float32) + corr[sel], 0, 255).astype(np.uint8)
        return out
    except cv2.error:
        pass

    # 兜底：全局常数偏移
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1,) * 2)
    outer = (cv2.dilate(m8, k) > 0) & ~sel      # 外圈：原图，可信
    inner = sel & ~(cv2.erode(m8, k) > 0)       # 内圈：填充结果的边界
    if not outer.any() or not inner.any():
        return pred

    offset = original[outer].astype(np.float32).mean(axis=0) - \
        pred[inner].astype(np.float32).mean(axis=0)
    if not np.all(np.isfinite(offset)):
        return pred
    offset = np.clip(offset, -60.0, 60.0)

    # 只动遮罩**内部**：遮罩外的像素必须原样返回
    # （早期版本对整个数组做加法，把背景也一起平移了，测试专门盯住这点）
    out = pred.copy()
    out[sel] = np.clip(pred[sel].astype(np.float32) + offset, 0, 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- #
# 后端基类
# --------------------------------------------------------------------------- #
class BaseInpainter:
    """修复后端接口。"""

    #: "frame" = 逐帧调用；"clip" = 需要整段视频一起推理
    kind: str = "frame"
    display_name: str = "未命名"

    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        """释放资源（会话、临时文件等）。"""

    def describe(self) -> str:
        return self.display_name

    def __enter__(self) -> BaseInpainter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class OpenCVInpainter(BaseInpainter):
    """快速模式：OpenCV 传统修复（Telea / Navier-Stokes）。

    优点：零依赖、毫秒级、CPU 即可；缺点：大遮罩或强纹理背景会糊。
    """

    kind = "frame"

    def __init__(self, method: str = "telea", radius: int = 3):
        self.method_name = "telea" if str(method).lower().startswith("t") else "ns"
        self.method = cv2.INPAINT_TELEA if self.method_name == "telea" else cv2.INPAINT_NS
        self.radius = max(1, int(radius))
        self.display_name = f"OpenCV inpaint（{self.method_name.upper()}，半径 {self.radius}）"

    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return frame
        # 只在整个遮罩包围盒（外扩一点）内修复：遮罩外的像素严格不动，
        # 既省时间（1080p 下水印通常只占 1%~3%），也避免误改画面。
        box = mask_bbox(mask, padding=self.radius + 8)
        if box is None:
            return frame
        bx, by, bw, bh = box
        roi = frame[by:by + bh, bx:bx + bw]
        roi_mask = mask[by:by + bh, bx:bx + bw]
        pred = cv2.inpaint(roi, roi_mask, self.radius, self.method)
        # 和 LaMa 走同一套无缝融合，保证两种后端观感一致
        pred = match_surroundings(pred, roi, roi_mask)
        out = frame.copy()
        region = out[by:by + bh, bx:bx + bw]
        sel = roi_mask > 0
        region[sel] = pred[sel]
        return out


# --------------------------------------------------------------------------- #
# LaMa（ONNX Runtime）
# --------------------------------------------------------------------------- #
class LamaOnnxInpainter(BaseInpainter):
    """高质量模式：LaMa（Large-Mask Inpainting）ONNX 推理。

    模型输入（最常见的一种导出格式，两个输入）：
        image : float32 [1, 3, H, W]，RGB，取值范围 0~1，水印区域已被置 0
        mask  : float32 [1, 1, H, W]，0/1
    模型输出：
        [1, 3, H, W] float32，RGB，0~1

    同时兼容“单输入 4 通道（RGB+mask）”的导出格式。
    推理只在遮罩包围盒（外扩 context_ratio）内进行，速度可提升 3~10 倍。
    """

    kind = "frame"

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        prefer_gpu: bool = True,
        context_ratio: float = 0.6,
        min_context: int = 48,
        max_side: int = 1920,
        feather: int = 0,
        pad_to: int = 8,
        log: Callable[[str], None] | None = None,
    ):
        self.log = log or (lambda _msg: None)
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"未找到 LaMa 模型文件：{self.model_path}\n"
                f"请把 lama_fp32.onnx 放到 models/ 目录，或在界面中重新选择。"
            )

        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 onnxruntime，无法使用高质量模式。\n"
                "安装：pip install onnxruntime        （CPU）\n"
                "或  ：pip install onnxruntime-gpu    （NVIDIA GPU）"
            ) from exc

        self.context_ratio = float(context_ratio)
        self.min_context = int(min_context)
        self.max_side = int(max_side)
        self.feather = int(feather)
        self.pad_to = max(1, int(pad_to))

        providers = pick_onnx_providers(prefer_gpu)
        if not providers:
            providers = ["CPUExecutionProvider"]

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 0  # 0 = 交给 ORT 按核数自动决定
        try:
            self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=providers)
        except Exception as exc:  # noqa: BLE001
            # 常见原因：选了 CUDA provider 但缺 cudnn/cublas，自动降级到 CPU 重试
            self.log(f"[LaMa] 使用 {providers} 初始化失败（{exc}），降级到 CPU 重试")
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
            )

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.two_input = len(self.input_names) >= 2
        self._range_logged = False
        self._cpu_fallback_done = False

        # 探测模型是否要求固定输入尺寸（很多 LaMa 的 ONNX 导出是 512x512 固定输入；
        # 也有一些是动态 H/W）。固定尺寸时必须先缩放到该尺寸，否则 ORT 直接报错。
        first_input = self.session.get_inputs()[0]
        self.fixed_size: tuple[int, int] | None = None
        shape = list(first_input.shape)
        if len(shape) == 4:
            h_dim, w_dim = shape[2], shape[3]
            if isinstance(h_dim, int) and isinstance(w_dim, int) and h_dim > 0 and w_dim > 0:
                self.fixed_size = (int(w_dim), int(h_dim))

        active = self.session.get_providers()
        self.device = "GPU" if any("CPU" not in p for p in active) else "CPU"
        self.display_name = f"LaMa ONNX（{self.device}，{self.model_path.name}）"
        self.log(
            f"[LaMa] 模型已加载：{self.model_path.name} | providers={active} | "
            f"输入={self.input_names} | "
            f"输入尺寸={'固定 ' + str(self.fixed_size) if self.fixed_size else '动态'}"
        )

    # -- 内部工具 ---------------------------------------------------------- #
    def _infer(self, bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """对一小块已经缩放好的图像做一次推理，返回同尺寸 BGR 结果。"""
        h, w = bgr.shape[:2]
        # 注意维度顺序：模型输入是 NCHW，必须先转置再与 mask 相乘
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))[None]               # [1,3,H,W]
        m = (mask > 127).astype(np.float32)[None, None]        # [1,1,H,W]
        img = (chw * (1.0 - m)).astype(np.float32)             # 把待修复区域挖空

        if self.two_input:
            feed = {self.input_names[0]: img, self.input_names[1]: m}
        else:
            # 兼容单输入 4 通道（RGB + mask）的导出格式
            feed = {self.input_names[0]: np.concatenate([img, m], axis=1)}

        try:
            out = np.asarray(self.session.run(self.output_names[:1], feed)[0])
        except Exception as exc:  # noqa: BLE001
            # GPU provider 在**推理阶段**才炸的情况并不少见（例如 DirectML 遇到
            # LaMa 的 FFC 模块里的 MatMul 会直接崩）。此时会话已经建好了，
            # __init__ 里的降级逻辑救不了，必须在运行期兜底，否则整个任务挂掉。
            if self._cpu_fallback_done or self.device == "CPU":
                raise
            self.log(f"[LaMa] GPU 推理失败（{type(exc).__name__}），自动切换 CPU 重试")
            self._switch_to_cpu()
            out = np.asarray(self.session.run(self.output_names[:1], feed)[0])

        if out.ndim == 4:
            out = out[0]
        if out.shape[0] == 3:
            out = np.transpose(out, (1, 2, 0))
        out = out[:h, :w]
        out = self._to_uint8(out)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def _switch_to_cpu(self) -> None:
        """把当前会话换成纯 CPU 会话（只做一次）。"""
        import onnxruntime as ort  # type: ignore

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.device = "CPU"
        self._cpu_fallback_done = True
        self.display_name = f"LaMa ONNX（CPU 兜底，{self.model_path.name}）"
        self.log("[LaMa] 已切换到 CPU。若想用 GPU，请确认 CUDA/cuDNN 版本与 "
                 "onnxruntime-gpu 匹配（ORT 1.31 需要 CUDA 13 + cuDNN 9）。")

    def _to_uint8(self, out: np.ndarray) -> np.ndarray:
        """把模型输出转成 uint8，自动识别它到底是 0~1 还是 0~255。

        不同 LaMa ONNX 导出的输出范围并不统一：
        官方训练代码输出 0~1，但社区导出（例如 Carve/LaMa-ONNX）常常直接
        输出 0~255。早期版本无条件 `* 255`，遇到 0~255 的模型就会把整块
        修复区削顶成**纯白**——看起来像"模型完全失效"，其实是量纲搞错了。

        判定方法：取 99.9 分位数（避免个别离群值干扰）。
        0~1 的输出几乎不可能超过 2.0，0~255 的输出背景通常远大于 2.0。
        """
        finite = out[np.isfinite(out)]
        if finite.size == 0:
            return np.zeros(out.shape[:2] + (3,), np.uint8)
        hi = float(np.percentile(finite, 99.9))
        if hi > 2.0:
            if not self._range_logged:
                self.log(f"[LaMa] 检测到模型输出为 0~255 量纲（p99.9={hi:.0f}）")
                self._range_logged = True
            return np.clip(out, 0, 255).astype(np.uint8)
        if not self._range_logged:
            self.log(f"[LaMa] 检测到模型输出为 0~1 量纲（p99.9={hi:.3f}）")
            self._range_logged = True
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)

    def _decide_infer_size(self, w: int, h: int) -> tuple[int, int]:
        """决定实际喂给模型的尺寸。"""
        if self.fixed_size is not None:
            return self.fixed_size
        iw, ih = w, h
        if self.max_side > 0 and max(iw, ih) > self.max_side:
            s = self.max_side / float(max(iw, ih))
            iw, ih = max(8, int(iw * s)), max(8, int(ih * s))
        iw += (self.pad_to - iw % self.pad_to) % self.pad_to
        ih += (self.pad_to - ih % self.pad_to) % self.pad_to
        return max(8, iw), max(8, ih)

    @staticmethod
    def _letterbox(
        roi: np.ndarray, roi_mask: np.ndarray, iw: int, ih: int
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
        """等比缩放后居中补边到 (iw, ih)，返回 (图, 遮罩, 有效区域)。

        为什么不能直接 resize：
        多数 LaMa 的 ONNX 导出是**固定 512×512** 输入，而实际的遮罩 ROI
        往往是很扁的一条（例如 627×336）。直接拉伸会把几何比例压变形
        （横向压 0.82、纵向拉 1.52），而模型是在自然图像上训练的，
        形变会明显拉低修复质量。等比缩放 + 补边就没有这个问题。

        补边用 BORDER_REPLICATE 而不是黑边：黑边会被模型当成"真实内容"，
        污染边缘处的推理结果。
        """
        h, w = roi.shape[:2]
        scale = min(iw / float(w), ih / float(h))
        nw = min(iw, max(8, int(round(w * scale))))
        nh = min(ih, max(8, int(round(h * scale))))

        interp = cv2.INTER_AREA if nw * nh < w * h else cv2.INTER_CUBIC
        img = cv2.resize(roi, (nw, nh), interpolation=interp)
        msk = cv2.resize(roi_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        ox, oy = (iw - nw) // 2, (ih - nh) // 2
        img = cv2.copyMakeBorder(img, oy, ih - nh - oy, ox, iw - nw - ox, cv2.BORDER_REPLICATE)
        msk = cv2.copyMakeBorder(msk, oy, ih - nh - oy, ox, iw - nw - ox,
                                 cv2.BORDER_CONSTANT, value=0)
        return img, msk, (ox, oy, nw, nh)

    # -- 主接口 ------------------------------------------------------------ #
    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if mask is None or not mask.any():
            return frame

        fh, fw = frame.shape[:2]
        box = mask_bbox(mask)
        if box is None:
            return frame
        bx, by, bw, bh = box

        # 只在遮罩包围盒（外扩 context）内推理：LaMa 是全卷积的，
        # 局部上下文足够，速度却能快 3~10 倍。
        #
        # 优化：若模型输入尺寸固定（多数 LaMa 导出都是 512×512），
        # 且水印包围盒塞得下，就直接把 ROI 取成**模型原生尺寸**。
        # 这样 roi 尺寸 == 模型输入尺寸，走的是"完全不缩放"的分支——
        # 细节一次采样都不损失。否则要先缩放进去、再把结果放大回来，
        # 一轮往返下来细结构（细线、小字）会明显变软。
        native = None
        if self.fixed_size is not None:
            tw, th = self.fixed_size
            if bw <= tw and bh <= th and fw >= tw and fh >= th:
                native = (tw, th)

        if native is not None:
            tw, th = native
            cx, cy = bx + bw // 2, by + bh // 2
            x0 = min(max(0, cx - tw // 2), max(0, fw - tw))
            y0 = min(max(0, cy - th // 2), max(0, fh - th))
            x1, y1 = min(fw, x0 + tw), min(fh, y0 + th)
        else:
            ctx = max(self.min_context, int(round(max(bw, bh) * self.context_ratio)))
            x0 = max(0, bx - ctx)
            y0 = max(0, by - ctx)
            x1 = min(fw, bx + bw + ctx)
            y1 = min(fh, by + bh + ctx)

        roi = frame[y0:y1, x0:x1]
        roi_mask = mask[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]

        iw, ih = self._decide_infer_size(rw, rh)
        if (iw, ih) == (rw, rh):
            roi_in, mask_in = roi, roi_mask
            inner = None
        elif self.fixed_size is not None:
            # 固定输入尺寸的模型（多数 LaMa 导出都是 512×512）：
            # 必须等比缩放 + 补边，直接拉伸会把几何比例压变形，明显拉低修复质量。
            roi_in, mask_in, inner = self._letterbox(roi, roi_mask, iw, ih)
        else:
            interp = cv2.INTER_AREA if iw * ih < rw * rh else cv2.INTER_CUBIC
            roi_in = cv2.resize(roi, (iw, ih), interpolation=interp)
            mask_in = cv2.resize(roi_mask, (iw, ih), interpolation=cv2.INTER_NEAREST)
            inner = None

        pred = self._infer(roi_in, mask_in)

        if inner is not None:
            ox, oy, nw, nh = inner
            pred = pred[oy:oy + nh, ox:ox + nw]
            pred = cv2.resize(pred, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
        elif (iw, ih) != (rw, rh):
            pred = cv2.resize(pred, (rw, rh), interpolation=cv2.INTER_LANCZOS4)

        # 无缝融合：先把填充结果的整体色阶对齐到遮罩外圈，
        # 否则边界会出现一块"水印形状的灰斑"（实测可差 24 个灰阶）。
        pred = match_surroundings(pred, roi, roi_mask)

        # 只在遮罩内替换，遮罩外严格保留原像素（非水印区域画质零损失）
        out = frame.copy()
        region = out[y0:y1, x0:x1]
        if self.feather > 0:
            alpha = soft_mask(roi_mask, self.feather)[..., None]
            blended = pred.astype(np.float32) * alpha + region.astype(np.float32) * (1.0 - alpha)
            region[:] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            sel = roi_mask > 0
            region[sel] = pred[sel]
        return out

    def close(self) -> None:
        self.session = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# 自适应模式：按帧难度在"快速"与"AI"之间切换
# --------------------------------------------------------------------------- #
class HybridInpainter(BaseInpainter):
    """自适应修复：易帧走快速算法，难帧才动用 AI 模型。

    动机
    ----
    AI 模型（LaMa）的输入尺寸常常是**写死的**（例如 512×512），于是不管水印
    多小，每帧都要付一次完整推理的代价。实测：水印只占画面 0.61%，模型却要
    吃 512×512，95% 的算力花在了水印之外。

    而一个视频里真正"难修"的帧通常只占少数——背景大片平坦时，OpenCV inpaint
    的结果肉眼完全看不出痕迹；只有当水印压在细密纹理/文字上时，传统算法才会
    糊成一团。于是：

        背景平坦 → OpenCV inpaint   （24 ms）
        背景有结构 → LaMa            （122 ms）

    在本项目实测的 5 分钟 1080p60 素材上，这样能把全片从 ~47 分钟压到
    ~20 分钟，而观感几乎没有差别。

    防抖
    ----
    逐帧独立判断会导致算法频繁切换，切换点可能出现亮度/质感跳变。
    这里用**双阈值滞回**：分数高于 high 才切到 AI，低于 low 才切回快速，
    中间区域保持上一次的选择。再叠加管线里的光流时序平滑，肉眼基本看不出。
    """

    kind = "frame"

    def __init__(
        self,
        fast: BaseInpainter,
        ai_factory: Callable[[], BaseInpainter],
        *,
        threshold_high: float = 12.0,
        threshold_low: float = 6.0,
        ring: int = 24,
        log: Optional[Callable[[str], None]] = None,
    ):
        self.fast = fast
        self._ai_factory = ai_factory
        self._ai: Optional[BaseInpainter] = None
        self.threshold_high = float(threshold_high)
        self.threshold_low = min(float(threshold_low), float(threshold_high))
        self.ring = max(6, int(ring))
        self.log = log or (lambda _m: None)

        self._use_ai = False
        self.ai_frames = 0
        self.fast_frames = 0
        self.switches = 0
        self.display_name = f"自适应（难帧用 AI，易帧用 {fast.display_name}）"

    # ------------------------------------------------------------------ #
    def difficulty(self, frame: np.ndarray, mask: np.ndarray) -> float:
        """估算这一帧"难不难修"，返回综合难度分。

        两个分量取较大值：

        **平均梯度** —— 背景是细密纹理/文字时很高。传统 inpaint 会糊成一片。

        **p90 梯度** —— 捕捉"孤立的强边缘"：比如细亮条、物体轮廓线。
        这类结构平均梯度不高（内部是平的），但扩散式填充**接不上**
        它的走向，会糊成一排鳞片状光斑。
        实测：某帧背景是一条平滑亮横条，平均梯度只有 5.8（被判成易修），
        而 p90 是 11.0；同一批帧里真正的平坦帧 p90 只有 4.0。
        只看平均值会漏掉这类帧，导致本该校用 AI 的帧被交给 OpenCV。
        """
        box = mask_bbox(mask, padding=self.ring)
        if box is None:
            return 0.0
        x, y, w, h = box
        fh, fw = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(fw, x + w), min(fh, y + h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return 0.0

        roi = frame[y0:y1, x0:x1]
        inner = mask[y0:y1, x0:x1] > 0
        ring_px = ~inner
        if not ring_px.any():
            return 0.0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)[ring_px]
        if mag.size == 0:
            return 0.0

        mean_g = float(mag.mean())
        p90_g = float(np.percentile(mag, 90))
        return max(mean_g, p90_g)

    # ------------------------------------------------------------------ #
    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if mask is None or not mask.any():
            return frame

        score = self.difficulty(frame, mask)

        # 双阈值滞回，避免在阈值附近来回横跳
        if not self._use_ai and score >= self.threshold_high:
            self._use_ai = True
            self.switches += 1
        elif self._use_ai and score <= self.threshold_low:
            self._use_ai = False
            self.switches += 1

        if self._use_ai:
            if self._ai is None:
                self.log(f"[自适应] 遇到难帧（梯度 {score:.1f} ≥ {self.threshold_high:.0f}），加载 AI 模型…")
                self._ai = self._ai_factory()
                self.log(f"[自适应] AI 后端就绪：{self._ai.describe()}")
            self.ai_frames += 1
            return self._ai.inpaint(frame, mask)

        self.fast_frames += 1
        return self.fast.inpaint(frame, mask)

    def close(self) -> None:
        try:
            self.fast.close()
        except Exception:  # noqa: BLE001
            pass
        if self._ai is not None:
            try:
                self._ai.close()
            except Exception:  # noqa: BLE001
                pass

    def stats_line(self) -> str:
        total = self.ai_frames + self.fast_frames
        if not total:
            return "自适应：未处理任何帧"
        return (
            f"自适应统计：共 {total} 帧 | 快速 {self.fast_frames} 帧"
            f"（{self.fast_frames / total * 100:.0f}%）| "
            f"AI {self.ai_frames} 帧（{self.ai_frames / total * 100:.0f}%）| "
            f"切换 {self.switches} 次"
        )


# --------------------------------------------------------------------------- #
# 平坦背景拉平（所有后端通用的后处理）
# --------------------------------------------------------------------------- #
def _ring_band(mask: np.ndarray, inner: int = 3, outer: int = 15) -> np.ndarray:
    """遮罩外一圈的环带（不含遮罩本身）。"""
    m = (mask > 0).astype(np.uint8)
    ki = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner * 2 + 1,) * 2)
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer * 2 + 1,) * 2)
    return (cv2.dilate(m, ko) > 0) & ~(cv2.dilate(m, ki) > 0)


def smooth_fill(frame: np.ndarray, mask: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """归一化卷积填充：只用遮罩外像素做平滑外推。

    这是纯色/缓慢渐变背景上的**精确解**——它不会生成任何"细节"，
    因为那种背景本来就没有细节可生成。
    """
    w = (mask == 0).astype(np.float32)
    num = cv2.GaussianBlur(frame.astype(np.float32) * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return num / np.maximum(den, 1e-3)[..., None]


def flatten_flat_regions(
    frame: np.ndarray,
    restored: np.ndarray,
    mask: np.ndarray,
    *,
    flat_std: float = 2.5,
    textured_std: float = 8.0,
) -> np.ndarray:
    """背景很平坦时，把模型"发挥"出来的噪声拉平。

    为什么必须要有这一步
    ------------------
    LaMa 这类模型被训练成"补出合理细节"，所以哪怕面对一整片纯黑，
    它也会生成纹理。实测本项目 11.3s 那一帧（画面几乎全黑，背景 std=0.3）：
    LaMa 填充区内的 std 高达 **25**，是外圈的 **74 倍**——提亮后就是一整片
    彩色噪点，形状还正好是水印的轮廓，看起来像"水印没去干净"。

    而同样的区域用平滑填充，std 只有 **0.1**（比 LaMa 干净 218 倍），
    因为它不给平坦背景硬加细节。

    所以按外圈的实际起伏做一个平滑过渡：
      外圈 std < flat_std    → 完全用平滑填充（平坦背景，精确解）
      外圈 std > textured_std → 完全保留模型结果（有结构，需要它来补）
    """
    m = mask > 0
    if not m.any():
        return restored
    ring = _ring_band(mask)
    if not ring.any():
        return restored

    ring_std = float(restored[ring].astype(np.float32).std(axis=0).mean())
    t = float(
        np.clip((ring_std - flat_std) / max(1e-6, textured_std - flat_std), 0.0, 1.0)
    )
    t = t * t * (3.0 - 2.0 * t)          # smoothstep
    if t >= 0.999:
        return restored

    sf = smooth_fill(frame, mask)
    out = restored.copy()
    out[m] = np.clip(sf * (1.0 - t) + restored.astype(np.float32) * t, 0, 255)[m].astype(
        np.uint8
    )
    return out


# --------------------------------------------------------------------------- #
# ProPainter（视频级修复，外部仓库）
# --------------------------------------------------------------------------- #
class ProPainterBackend(BaseInpainter):
    """视频级修复后端：调用 ProPainter 官方仓库的推理脚本。

    工作方式（clip 模式）：
      1. 管线把待处理区间的帧导出为 PNG（frames/）与遮罩 PNG（masks/）；
      2. 调用 external/ProPainter/inference_propainter.py；
      3. 读取输出帧目录中的结果 PNG，替换回原帧。

    前置条件（需用户自行准备，本程序不附带模型权重）：
      git clone https://github.com/sczhou/ProPainter external/ProPainter
      按其 README 下载权重到 external/ProPainter/weights/
    """

    kind = "clip"
    #: 只把水印附近区域送去推理（1080p 全画幅会让 8GB 显卡 OOM）
    roi_crop = True

    def __init__(
        self,
        repo_dir: str | os.PathLike,
        *,
        python_exe: str | None = None,
        extra_args: Sequence[str] | None = None,
        log: Callable[[str], None] | None = None,
    ):
        self.log = log or (lambda _msg: None)
        self.repo_dir = Path(repo_dir)
        self.script = self.repo_dir / "inference_propainter.py"
        # 打包成 exe 之后 sys.executable 指向的是**本程序的 exe**，不是 Python
        # 解释器，拿它去跑推理脚本必然失败。而且 PyTorch 有 2.9 GB，不可能
        # 打进发布包。所以这个检查放在最前面——它才是根本的阻塞点，
        # 比"仓库缺失"更值得优先告诉用户。
        if getattr(sys, "frozen", False) and not python_exe:
            raise RuntimeError(
                "ProPainter 需要真实的 Python 解释器，但当前是打包后的程序。\n"
                "（PyTorch 约 2.9 GB，未打进本程序；仓库也不随包分发）\n"
                "请任选一种方式：\n"
                "  1. 从源码运行：python -m app.main --mode propainter ...\n"
                "  2. 用 --python 指定一个已装好 torch 的 Python，例如：\n"
                "     --python C:\\Python312\\python.exe\n"
                "准备步骤见 README「ProPainter 视频级修复」章节。"
            )
        if not self.script.is_file():
            raise FileNotFoundError(
                f"未找到 ProPainter 推理脚本：{self.script}\n"
                f"请先克隆官方仓库：\n"
                f"  git clone https://github.com/sczhou/ProPainter external/ProPainter\n"
                f"并下载权重到 external/ProPainter/weights/（ProPainter.pth、"
                f"recurrent_flow_completion.pth、raft-things.pth）"
            )
        self.python_exe = python_exe or sys.executable
        self.extra_args = list(extra_args or [])
        self.display_name = f"ProPainter（视频级，{self.repo_dir.name}）"

    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise RuntimeError("ProPainter 是视频级后端，需通过 process_clip() 调用。")

    def process_clip(
        self,
        frames_dir: Path,
        masks_dir: Path,
        out_dir: Path,
        *,
        fp16: bool = True,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Path:
        """调用 ProPainter 处理整段帧序列，返回输出帧目录。"""
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.python_exe, str(self.script),
            "--video", str(frames_dir),
            "--mask", str(masks_dir),
            "--output", str(out_dir),
            "--save_frames",
        ]
        if fp16:
            cmd.append("--fp16")
        cmd += self.extra_args

        self.log(f"[ProPainter] 执行：{' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.repo_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)} if os.name == "nt" else {}),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if is_cancelled and is_cancelled():
                proc.kill()
                raise RuntimeError("用户取消")
            line = line.rstrip()
            if line:
                self.log(f"[ProPainter] {line}")
        if proc.wait() != 0:
            raise RuntimeError("ProPainter 推理失败，请检查其依赖与模型权重是否就绪。")

        # ProPainter 会在 output 下创建 <clip_name>/inpaint_out 之类的目录，这里做一次搜索
        candidates = [p for p in out_dir.rglob("*") if p.is_dir() and any(p.glob("*.png"))]
        if not candidates:
            raise RuntimeError(f"ProPainter 未输出任何帧，请检查 {out_dir}")
        best = max(candidates, key=lambda p: len(list(p.glob("*.png"))))
        return best


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
INPAINT_MODES = {
    "opencv": "快速模式 · OpenCV inpaint（最快，难帧会糊）",
    "lama": "高质量模式 · LaMa 全程 AI（画质最稳定，推荐）",
    "auto": "自适应模式 · 难帧用 AI（更快，但方法切换可能有轻微跳变）",
    "propainter": "视频级模式 · ProPainter（需外部环境）",
}


def create_inpainter(
    mode: str,
    *,
    log: Callable[[str], None] | None = None,
    prefer_gpu: bool = True,
    **kwargs,
) -> BaseInpainter:
    """按模式创建修复后端。

    mode: "opencv" | "auto" | "lama" | "propainter"
    kwargs:
        opencv     -> method, radius
        auto       -> 上面两组参数都接受；另有 threshold_high / threshold_low / ring
        lama       -> model_path, context_ratio, feather, max_side
        propainter -> repo_dir, python_exe, extra_args
    """
    mode = (mode or "opencv").lower()
    if mode == "opencv":
        return OpenCVInpainter(
            method=kwargs.get("method", "telea"),
            radius=int(kwargs.get("radius", 3)),
        )
    if mode == "auto":
        fast = OpenCVInpainter(
            method=kwargs.get("method", "telea"),
            radius=int(kwargs.get("radius", 3)),
        )

        def _make_lama() -> BaseInpainter:
            # 延迟到真的遇到难帧才加载模型：整片都很平的话，
            # 连 200MB 模型的加载时间和显存都省了。
            return create_inpainter("lama", log=log, prefer_gpu=prefer_gpu, **kwargs)

        return HybridInpainter(
            fast,
            _make_lama,
            threshold_high=float(kwargs.get("threshold_high", 12.0)),
            threshold_low=float(kwargs.get("threshold_low", 6.0)),
            ring=int(kwargs.get("ring", 24)),
            log=log,
        )
    if mode == "lama":
        model_path = kwargs.get("model_path")
        if not model_path:
            from ..config import find_model

            found = find_model()
            if found:
                model_path = str(found)
        if not model_path:
            from ..config import model_search_dirs

            searched = "\n  ".join(str(d) for d in model_search_dirs())
            raise FileNotFoundError(
                "未找到 LaMa 模型。\n"
                "请把 lama_fp32.onnx 放到下列任一目录（会按顺序查找）：\n  "
                + searched
                + "\n下载方式见 README「高质量模式接入」章节。"
            )
        return LamaOnnxInpainter(
            model_path,
            prefer_gpu=prefer_gpu,
            context_ratio=float(kwargs.get("context_ratio", 0.6)),
            # 默认不羽化（feather=0）。
            # 羽化会把遮罩边缘的**原始像素**按 alpha 混回来——如果遮罩是精确
            # 贴合水印形状的，那些被混回来的正是没修干净的水印边缘，
            # 结果就是水印留下淡淡一圈轮廓残影。
            # 只有在用矩形遮罩、需要柔化接缝时才值得开一点点。
            feather=int(kwargs.get("feather", 0)),
            max_side=int(kwargs.get("max_side", 1920)),
            log=log,
        )
    if mode == "propainter":
        repo = kwargs.get("repo_dir")
        if not repo:
            from ..config import app_root

            repo = app_root() / "external" / "ProPainter"
        return ProPainterBackend(
            repo,
            python_exe=kwargs.get("python_exe"),
            extra_args=kwargs.get("extra_args"),
            log=log,
        )
    raise ValueError(f"未知的修复模式：{mode}")
