"""架构层测试：契约、决策矩阵、切分、OOM 降级、进程隔离不变量。

这些测试**不需要 GPU**，也不加载真实模型：
- 决策矩阵用注入的假读数；
- 调度器用 FakeTransport 注入 OOM 剧本；
- 惰性导入用 sys.modules 断言。
因此可以在 CI / 纯 CPU 机器上全量运行。
"""

from __future__ import annotations

import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _sandbox  # noqa: E402  (测试临时目录统一清理)

_sandbox.install()

from app.engines.registry import (  # noqa: E402
    DEFAULT_CHAIN_8GB,
    ENGINE_SPECS,
    EXPERIMENT_CHAIN,
    chain_from,
    get_spec,
    profiles_summary,
    validate_registry,
)
from app.services.hardware import (  # noqa: E402
    RESERVED_GB,
    SAFE_RATIO,
    VramReading,
    detect_vram_budget_gb,
    select_engine_by_budget,
)
from app.services.scheduler import (  # noqa: E402
    JobSpec,
    LocalTransport,
    SchedulerConfig,
    TaskScheduler,
)
from app.workers.protocol import (  # noqa: E402
    CancelJob,
    Cancelled,
    Done,
    ErrorMsg,
    FrameBatch,
    FrameDone,
    OOMEvent,
    Progress,
    ResourceReport,
    Shutdown,
    StartEngine,
    is_oom_message,
    split_subvideos,
    verify_split,
)

FAILED: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        FAILED.append(name)


# --------------------------------------------------------------------------- #
# 1. 惰性导入：GUI 进程不得被拖入重型运行时
# --------------------------------------------------------------------------- #
def test_registry_is_lazy() -> None:
    print("\n--- 惰性导入（GUI 进程零重型运行时）---")
    # 走到这里时本进程已经 import 过 app.engines / app.services
    import app.engines  # noqa: F401
    import app.services  # noqa: F401

    heavy = [m for m in ("onnxruntime", "torch") if m in sys.modules]
    check("import app.engines/services 未加载 torch/onnxruntime", not heavy, f"已加载 {heavy}")

    summary = profiles_summary()
    check("画像摘要可读（不需要重型 import）", len(summary) == len(ENGINE_SPECS),
          f"{len(summary)} 个 Engine")
    check("画像里含最低/推荐显存",
          all("min_vram_gb" in s and "recommended_vram_gb" in s for s in summary))

    # 具体 Engine 模块同样不应被预加载
    engine_mods = [s.module for s in ENGINE_SPECS.values()]
    loaded = [m for m in engine_mods if m in sys.modules]
    check("具体 Engine 模块未被预加载", not loaded, f"{loaded}")


# --------------------------------------------------------------------------- #
# 2. 注册表自检与降级链收敛
# --------------------------------------------------------------------------- #
def test_registry_integrity() -> None:
    print("\n--- 注册表与降级链 ---")
    problems = validate_registry()
    check("注册表静态自检通过", not problems, f"{problems}")
    check("所有非兜底链都以 opencv 结尾",
          all(s.fallback_chain[-1] == "opencv" for s in ENGINE_SPECS.values() if s.fallback_chain))
    check("默认链最后是 opencv", DEFAULT_CHAIN_8GB[-1] == "opencv", f"{DEFAULT_CHAIN_8GB}")
    check("实验链首位是 diffueraser", EXPERIMENT_CHAIN[0] == "diffueraser", f"{EXPERIMENT_CHAIN}")
    check("chain_from(propainter) 含 opencv", "opencv" in chain_from("propainter"))
    check("每个 Engine 都有参数阶梯",
          all(len(s.param_ladder) >= 1 for s in ENGINE_SPECS.values()))

    # ProPainter 的阶梯必须严格按"只动一个维度"收缩
    ladder = get_spec("propainter").param_ladder
    check("ProPainter 阶梯有 5 级（4 步收缩 + 起点）", len(ladder) == 5, f"{len(ladder)}")
    check("阶梯逐级递减 subvideo_length",
          ladder[0]["subvideo_length"] >= ladder[1]["subvideo_length"])
    check("阶梯末级把分辨率降到 0.5 倍", ladder[-1]["resize_ratio"] == 0.5)


# --------------------------------------------------------------------------- #
# 3. 显存预算：三源取最小 × 0.85
# --------------------------------------------------------------------------- #
def test_vram_budget() -> None:
    print("\n--- 显存预算（三源取最小）---")
    readings = [
        VramReading("pynvml", 7.20, 7.96, True, "RTX 5060 Laptop"),
        VramReading("nvidia-smi", 7.05, 7.96, True, "RTX 5060 Laptop"),
        VramReading("torch", 6.80, 7.93, True, "RTX 5060 Laptop"),
    ]
    # 用本机实测的三个读数（RTX 5060 Laptop 8GB, idle）
    readings = [
        VramReading("pynvml", 7.20, 7.96, True, "RTX 5060 Laptop"),
        VramReading("nvidia-smi", 7.20, 7.96, True, "RTX 5060 Laptop"),
        VramReading("torch", 6.88, 7.93, True, "RTX 5060 Laptop"),
    ]
    rep = detect_vram_budget_gb(readings=readings)
    want = 6.88 * SAFE_RATIO - RESERVED_GB
    check("取三源最小值（torch 视角最低）", abs(rep.raw_free_gb - 6.88) < 1e-6,
          f"{rep.raw_free_gb:.2f}GB")
    check("预算 = min×0.85（不再重复扣预留）", abs(rep.budget_gb - want) < 1e-6,
          f"{rep.budget_gb:.3f}GB（期望 {want:.3f}）")
    # 与提示词里"实测 6.0–6.8GB"的差异：min×0.85 = 5.85，属同一量级的保守估计。
    # 关键是不能让这台 8GB 卡被误判成纯 CPU —— 见 MIN_GPU_BUDGET_GB 的说明。
    check("8GB 卡预算落在 5.5~7.0GB 且能选到 GPU Engine",
          5.5 <= rep.budget_gb <= 7.0, f"{rep.budget_gb:.2f}GB")
    check("该预算下不会被误判为纯 CPU",
          select_engine_by_budget(rep.budget_gb, has_cuda=True).engine != "opencv",
          select_engine_by_budget(rep.budget_gb, has_cuda=True).engine)
    check("结构化字段完整（写日志用）",
          set(rep.as_dict()) >= {"checked_at", "gpu_name", "raw_free_gb", "budget_gb", "readings"})

    only_fail = [VramReading(s, None, None, False, "err") for s in ("pynvml", "nvidia-smi", "torch")]
    rep0 = detect_vram_budget_gb(readings=only_fail)
    check("三源全失败 → 预算 0 且判定无 CUDA",
          rep0.budget_gb == 0.0 and not rep0.has_cuda)


# --------------------------------------------------------------------------- #
# 4. 决策矩阵
# --------------------------------------------------------------------------- #
def test_decision_matrix() -> None:
    print("\n--- 决策矩阵 ---")
    cases = [
        (4.5, "opencv", 1, "低于 MIN_GPU_BUDGET_GB → CPU 基线"),
        (5.85, "migan", 1, "RTX 5060 8GB 实测落点"),
        (7.5, "migan", 1, "6~8GB 档"),
        (9.0, "migan", 2, "8~12GB 档，保守 2 路"),
        (13.0, "propainter", 3, "≥12GB"),
    ]
    for budget, engine, sessions, why in cases:
        plan = select_engine_by_budget(budget)
        ok = plan.engine == engine and plan.ort_parallel_sessions == sessions
        check(f"{budget:>4.1f}GB → {engine}（{sessions} 路）", ok,
              f"实际 {plan.engine}/{plan.ort_parallel_sessions} 路 · {why}")

    # 8GB 上显式选 ProPainter：必须自动降级到 480×360 而不是 720p
    plan = select_engine_by_budget(5.85, requested="propainter")
    check("8GB 显式选 ProPainter → 降级到 480×360",
          plan.engine == "propainter" and tuple(plan.params["resolution"]) == (480, 360),
          f"{plan.params.get('resolution')}")
    check("降级时 subvideo 收到 40", plan.params["subvideo_length"] == 40)

    # 实验模式
    plan = select_engine_by_budget(5.85, experiment_mode=True)
    check("实验模式 → diffueraser 且 ≤640×360",
          plan.engine == "diffueraser"
          and plan.params["width"] * plan.params["height"] <= 640 * 360,
          f"{plan.params['width']}×{plan.params['height']}")
    check("实验链包含 propainter 兜底", "propainter" in plan.chain)

    # 无 CUDA
    plan = select_engine_by_budget(32.0, has_cuda=False)
    check("无 CUDA 即使预算很高也走 opencv", plan.engine == "opencv", plan.engine)

    # 契约：chain[0] 必须就是 plan.engine（scheduler 用 chain[0] 启动进程）
    plans = [
        select_engine_by_budget(5.85),
        select_engine_by_budget(5.85, requested="propainter"),
        select_engine_by_budget(9.0),
        select_engine_by_budget(13.0),
        select_engine_by_budget(5.85, experiment_mode=True),
        select_engine_by_budget(5.85, requested="decouple_couple"),
        select_engine_by_budget(0.0),
    ]
    bad = [f"{p.engine}->chain[0]={p.chain[0]}" for p in plans if not p.chain or p.chain[0] != p.engine]
    check("每个计划的链都从自身 Engine 开始", not bad, "; ".join(bad) or f"{len(plans)} 个计划")


# --------------------------------------------------------------------------- #
# 5. sub-video 切分
# --------------------------------------------------------------------------- #
def test_subvideo_split() -> None:
    print("\n--- sub-video 切分（上下文重叠 / 无接缝重复）---")
    for n, length, overlap in [(1, 50, 4), (50, 50, 4), (51, 50, 4), (500, 50, 4), (120, 1, 0)]:
        blocks = split_subvideos(n, length, overlap)
        try:
            verify_split(blocks, n)
            ok = True
        except AssertionError as exc:
            ok = False
            print(f"    自检失败: {exc}")
        check(f"n={n} len={length} ov={overlap} 覆盖完整且无重复", ok, f"{len(blocks)} 块")

    blocks = split_subvideos(51, 50, 4)
    check("跨块时末块只补剩余帧", blocks[-1].end == 51 and blocks[-1].core_length <= 50,
          f"末块 core=[{blocks[-1].core_start},{blocks[-1].core_end})")
    check("相邻块之间有上下文重叠",
          blocks[0].end > blocks[1].start, f"{blocks[0].end} > {blocks[1].start}")

    raised = False
    try:
        split_subvideos(100, 10, 10)
    except ValueError:
        raised = True
    check("overlap >= length 时拒绝（防止死循环）", raised)


# --------------------------------------------------------------------------- #
# 6. 消息协议
# --------------------------------------------------------------------------- #
def test_protocol() -> None:
    print("\n--- 消息协议 ---")
    msgs = [
        StartEngine(job_id="j", engine="migan", params={"a": 1}, budget_gb=6.1),
        FrameBatch(job_id="j", seq=0, frames=[np.zeros((4, 4, 3), np.uint8)],
                   masks=[np.zeros((4, 4), np.uint8)]),
        CancelJob(job_id="j"),
        Shutdown(),
        Progress(job_id="j", done=1, total=2),
        ResourceReport(job_id="j", free_gb=6.8, total_gb=7.9, source="torch-in-worker"),
        OOMEvent(job_id="j", engine="propainter", step=2, params={"subvideo_length": 40},
                 action="shrink"),
        Cancelled(job_id="j"),
        Done(job_id="j", engine="migan", frames=10),
    ]
    ok = True
    for m in msgs:
        try:
            back = pickle.loads(pickle.dumps(m))
            if back.kind != m.kind:
                ok = False
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"    {type(m).__name__} 序列化失败: {exc}")
    check("所有控制消息可跨进程 pickle", ok, f"{len(msgs)} 种")

    err = ErrorMsg.from_exception("j", "migan", RuntimeError("boom"))
    check("ErrorMsg.from_exception 保留类型与消息",
          err.err_type == "RuntimeError" and "boom" in err.message)

    check("OOM 文本识别（ORT）", is_oom_message("CUDA out of memory. Tried to allocate 7.82 GiB"))
    check("OOM 文本识别（BFCArena）",
          is_oom_message("bfc_arena.cpp:1042] Failure during memory allocation"))
    check("OOM 文本识别（torch）", is_oom_message("torch.OutOfMemoryError: CUDA out of memory"))
    check("正常错误不被误判为 OOM", not is_oom_message("FileNotFoundError: model.onnx"))


# --------------------------------------------------------------------------- #
# 7. 调度器：正常路径（LocalTransport + OpenCV）
# --------------------------------------------------------------------------- #
def test_scheduler_normal() -> None:
    print("\n--- 调度器：正常路径 ---")
    h, w = 40, 60
    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(6)]
    masks = []
    for _ in frames:
        m = np.zeros((h, w), np.uint8)
        m[10:30, 20:40] = 255
        masks.append(m)

    plan = select_engine_by_budget(0.0)          # 无 GPU → opencv
    sched = TaskScheduler(
        plan,
        SchedulerConfig(models_dir=str(ROOT / "models"), budget_gb=0.0),
        transport_factory=lambda lg: LocalTransport(lg),
    )
    out = sched.process(frames, masks)

    check("输出帧数一致", len(out) == len(frames), f"{len(out)}")
    check("全部帧都被处理（无占位漏洞）",
          all(o.shape == (h, w, 3) for o in out), "形状正确")
    # 遮罩外像素必须逐位不变（Engine 铁律）
    outside_ok = True
    for i, (src, dst, m) in enumerate(zip(frames, out, masks)):
        sel = m == 0
        if not np.array_equal(src[sel], dst[sel]):
            outside_ok = False
            print(f"    第 {i} 帧遮罩外被改动")
            break
    check("遮罩外像素逐位不变", outside_ok)
    check("遮罩内确实被修复（与原帧不同）",
          any(not np.array_equal(s, o) for s, o in zip(frames, out)))
    check("记录了 Engine 使用情况", sched.stats.engine_used == "opencv", sched.stats.engine_used)


# --------------------------------------------------------------------------- #
# 8. 调度器：OOM 两级降级
# --------------------------------------------------------------------------- #
class FakeTransport:
    """按剧本回放事件的假传输层，用于验证降级逻辑。"""

    def __init__(self, script: list[list], log=None, fail_start=()):
        self.script = [list(s) for s in script]
        self.log = log or (lambda _m: None)
        self._queue: list = []
        self._batch = None
        self.starts: list[str] = []
        self.fail_start = set(fail_start)

    def start(self, job, engine, params, *, budget_gb, models_dir, work_dir):
        self.starts.append(engine)
        if engine in self.fail_start:
            from app.engines.base import EngineUnavailable

            raise EngineUnavailable(f"[{engine}] 模拟：模型缺失")

    def send_batch(self, batch):
        self._batch = batch
        self._queue = list(self.script.pop(0)) if self.script else [
            FrameDone(job_id=batch.job_id, seq=batch.seq,
                      frames=[f.copy() for f in batch.frames], elapsed_s=0.01)
        ]

    def recv(self, timeout):
        if not self._queue:
            return None
        return self._queue.pop(0)

    def cancel(self, job_id):
        self._queue = [Cancelled(job_id=job_id)]

    def stop(self):
        pass


def test_scheduler_oom_shrink_then_ok() -> None:
    print("\n--- 调度器：OOM 先收缩参数（不换 Engine）---")
    frames = [np.zeros((8, 8, 3), np.uint8)]
    masks = [np.zeros((8, 8), np.uint8)]
    batch_ok = [
        OOMEvent(job_id="j", engine="migan", step=1, params={"tile": 384}, action="shrink"),
        OOMEvent(job_id="j", engine="migan", step=1, params={"tile": 384}, action="shrink"),
        FrameDone(job_id="j", seq=0, frames=[frames[0].copy()], elapsed_s=0.1),
    ]
    plan = select_engine_by_budget(5.85)
    sched = TaskScheduler(
        plan, SchedulerConfig(models_dir="models", budget_gb=6.1),
        transport_factory=lambda lg: FakeTransport([batch_ok], lg),
    )
    out = sched.process(frames, masks)
    check("收缩后成功完成", len(out) == 1)
    check("记录了 2 次参数收缩", sched.stats.oom_shrinks == 2, f"{sched.stats.oom_shrinks}")
    check("未发生 Engine 切换", sched.stats.engine_switches == 0, f"{sched.stats.engine_switches}")


def test_scheduler_oom_switch_engine() -> None:
    print("\n--- 调度器：阶梯用尽 → 换 Engine ---")
    frames = [np.zeros((8, 8, 3), np.uint8)]
    masks = [np.zeros((8, 8), np.uint8)]

    def factory(log):
        # 每次新建的传输层都先报"阶梯用尽"，逼调度器换 Engine
        return FakeTransport([[OOMEvent(job_id="j", engine="propainter", step=4,
                                        params={}, action="switch_engine")]], log)

    plan = select_engine_by_budget(5.85, requested="propainter")
    sched = TaskScheduler(
        plan, SchedulerConfig(models_dir="models", budget_gb=6.1, max_engine_switches=2),
        transport_factory=factory,
    )
    raised = None
    try:
        sched.process(frames, masks)
    except RuntimeError as exc:
        raised = str(exc)
    check("切换次数用尽后明确报错（不静默吞掉）", raised is not None, str(raised)[:60])
    check("确实发生了 Engine 切换", sched.stats.engine_switches > 0,
          f"{sched.stats.engine_switches} 次")
    check("统计跟着实际引擎走（不是计划值）",
          sched.stats.engine_used == "lama",
          f"{plan.engine} → {sched.stats.engine_used}")


def test_scheduler_start_failure() -> None:
    print("\n--- 调度器：启动失败也要推进统计（计划值 ≠ 实际值）---")
    frames = [np.zeros((8, 8, 3), np.uint8)]
    masks = [np.zeros((8, 8), np.uint8)]
    plan = select_engine_by_budget(5.85)          # migan → lama → opencv
    sched = TaskScheduler(
        plan, SchedulerConfig(models_dir="models", budget_gb=6.1),
        transport_factory=lambda lg: FakeTransport([], lg, fail_start={"migan"}),
    )
    out = sched.process(frames, masks)
    events = [e.get("kind") for e in sched.stats.events]
    check("主 Engine 不可用时自动换下一个",
          len(out) == 1 and "start_failed" in events, f"events={events}")
    check("统计反映真正跑起来的引擎",
          sched.stats.engine_used == "lama",
          f"{plan.engine} → {sched.stats.engine_used}")


def test_scheduler_cancel() -> None:
    print("\n--- 调度器：取消穿透 ---")
    frames = [np.zeros((8, 8, 3), np.uint8) for _ in range(4)]
    masks = [np.zeros((8, 8), np.uint8) for _ in range(4)]
    plan = select_engine_by_budget(0.0)
    sched = TaskScheduler(
        plan, SchedulerConfig(models_dir="models", budget_gb=0.0),
        transport_factory=lambda lg: LocalTransport(lg),
        should_cancel=lambda: True,            # 一开始就取消
    )
    out = sched.process(frames, masks)
    check("取消后立即返回（不处理剩余块）", sched.stats.cancelled, f"cancelled={sched.stats.cancelled}")
    check("取消时仍返回与输入等长的列表", len(out) == len(frames))


# --------------------------------------------------------------------------- #
# 9. Worker 的参数阶梯推进
# --------------------------------------------------------------------------- #
def test_worker_ladder() -> None:
    print("\n--- Worker 参数阶梯推进 ---")
    from app.workers.inference_worker import _Worker

    w = _Worker("ort", None, None, None)
    w.engine_name = "propainter"
    w.step = 0
    seq = []
    while True:
        nxt = w._shrink()
        if nxt is None:
            break
        seq.append(nxt)
    check("阶梯共推进 4 次后停止", len(seq) == 4, f"{len(seq)} 次")
    check("末级 resize_ratio=0.5", seq[-1]["resize_ratio"] == 0.5, f"{seq[-1]}")
    check("推进过程单调（subvideo 不增大）",
          all(seq[i]["subvideo_length"] >= seq[i + 1]["subvideo_length"]
              for i in range(len(seq) - 1)))


# --------------------------------------------------------------------------- #
# 10. 配置加载
# --------------------------------------------------------------------------- #
def test_config_loader() -> None:
    print("\n--- 配置加载 ---")
    from app.services.config_loader import available_engines, load_config

    cfg = load_config(ROOT / "configs" / "engines.yaml")
    check("engines.yaml 加载成功", bool(cfg.path), cfg.path)
    check("硬件阈值与代码一致（YAML 覆盖一致）",
          abs(cfg.safe_ratio - SAFE_RATIO) < 1e-9 and abs(cfg.reserved_gb - RESERVED_GB) < 1e-9,
          f"{cfg.safe_ratio}/{cfg.reserved_gb}")
    check("降级链来自配置", cfg.chain[:2] == ("propainter", "migan"), f"{cfg.chain}")
    check("实验模式默认关闭", cfg.experiment_mode is False)
    check("diffueraser 默认禁用", not cfg.engine_enabled("diffueraser"))
    names = available_engines(cfg)
    check("可用 Engine 按配置顺序排列", names[0] == "propainter", f"{names}")

    merged = cfg.merged_params("propainter", get_spec("propainter").param_ladder[0])
    check("YAML 参数覆盖 ladder 起点",
          merged["subvideo_length"] == 40 and merged["resize_ratio"] == 1.0,
          f"subvideo={merged['subvideo_length']}")


# --------------------------------------------------------------------------- #
# 11. provider 选择：名单里有 ≠ 真能用
# --------------------------------------------------------------------------- #
def test_provider_pick() -> None:
    print("\n--- provider 选择（TensorRT 不能只看名单）---")
    from app.core import inpainter

    fake_available = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    orig_av = inpainter.onnx_available_providers
    orig_trt = inpainter.tensorrt_available
    orig_dll = inpainter.provider_dll_present
    saved_cache = dict(inpainter._GPU_CACHE)

    try:
        inpainter.onnx_available_providers = lambda: list(fake_available)  # type: ignore[assignment]
        inpainter.provider_dll_present = lambda _n: True  # type: ignore[assignment]

        # 名单里永远有 TRT，但库没装 → 不应该请求它
        inpainter.tensorrt_available = lambda: False  # type: ignore[assignment]
        picked = inpainter.pick_onnx_providers()
        check("没有 TRT 库时不请求 TRT", "TensorrtExecutionProvider" not in picked, f"{picked}")
        check("CUDA 顺位到第一", picked[0] == "CUDAExecutionProvider", f"{picked}")

        # 库真的在 → 才排第一
        inpainter.tensorrt_available = lambda: True  # type: ignore[assignment]
        picked = inpainter.pick_onnx_providers()
        check("有 TRT 库时才把它排第一", picked[0] == "TensorrtExecutionProvider", f"{picked}")

        # lite 包：名单里有 CUDA，但包里没有 provider DLL → 不能请求
        inpainter.provider_dll_present = lambda _n: False  # type: ignore[assignment]
        inpainter.tensorrt_available = lambda: False  # type: ignore[assignment]
        picked = inpainter.pick_onnx_providers()
        check("lite 包不请求 CUDA（避免无谓的 EP Error）",
              "CUDAExecutionProvider" not in picked, f"{picked}")
        check("lite 包只剩 CPU", picked == ["CPUExecutionProvider"], f"{picked}")
        inpainter.provider_dll_present = lambda _n: True  # type: ignore[assignment]

        # 没有 ORT → 空列表（调用方据此回落 OpenCV）
        inpainter.onnx_available_providers = lambda: []  # type: ignore[assignment]
        check("没有 ONNX Runtime 时返回空", inpainter.pick_onnx_providers() == [])

        # 强制 CPU
        inpainter.onnx_available_providers = lambda: list(fake_available)  # type: ignore[assignment]
        picked = inpainter.pick_onnx_providers(prefer_gpu=False)
        check("prefer_gpu=False 时 CPU 排第一", picked[0] == "CPUExecutionProvider", f"{picked}")
    finally:
        inpainter.onnx_available_providers = orig_av  # type: ignore[assignment]
        inpainter.tensorrt_available = orig_trt  # type: ignore[assignment]
        inpainter.provider_dll_present = orig_dll  # type: ignore[assignment]
        inpainter._GPU_CACHE.clear()
        inpainter._GPU_CACHE.update(saved_cache)


# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 74)
    print("架构层测试 · 契约 / 决策矩阵 / 调度 / 降级")
    print(f"工作目录：{ROOT}")
    print("=" * 74)

    test_registry_is_lazy()
    test_registry_integrity()
    test_vram_budget()
    test_decision_matrix()
    test_subvideo_split()
    test_protocol()
    test_scheduler_normal()
    test_scheduler_oom_shrink_then_ok()
    test_scheduler_oom_switch_engine()
    test_scheduler_start_failure()
    test_scheduler_cancel()
    test_worker_ladder()
    test_config_loader()
    test_provider_pick()

    print("\n" + "=" * 74)
    if FAILED:
        print(f"失败 {len(FAILED)} 项：")
        for n in FAILED:
            print(f"  - {n}")
        return 1
    print("全部通过 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
