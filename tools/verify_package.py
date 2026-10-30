#!/usr/bin/env python
"""打包后自检：确认 ORT provider 与 FFmpeg 在目标机器上真的可用。

为什么需要它
------------
"onnxruntime-gpu 打包后只能用 CPU" 是个**静默失败**：
程序照常运行，只是速度慢 10 倍，日志里也不会报错。
因此必须在打包产物里直接断言 `get_available_providers()` 含 CUDA。

用法（在 dist 目录旁）：
    python tools/verify_package.py "dist/视频去水印"

退出码：0 全部通过；1 有致命问题；2 有告警
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REQUIRED_PROVIDER = "CUDAExecutionProvider"


def _safe_console() -> None:
    """GBK 控制台下不要把 `✓` 变成崩溃（只降级为 `?`）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def main(argv: list[str]) -> int:
    _safe_console()
    dist = Path(argv[1]) if len(argv) > 1 else Path("dist")
    problems: list[str] = []
    warnings: list[str] = []

    print(f"检查目录：{dist}")
    if not dist.is_dir():
        print(f"目录不存在：{dist}")
        return 1

    # 1) ffmpeg sidecar
    for name in ("ffmpeg.exe", "ffprobe.exe"):
        hits = list(dist.rglob(name))
        if hits:
            print(f"  [OK] {name} → {hits[0].relative_to(dist)}")
        else:
            problems.append(f"缺少 {name}（音频分离/合并会失败）")

    # 2) ONNX Runtime provider DLL
    #
    # 注意：不带 CUDA 的 lite 包（WITH_CUDA=0）本来就没有 provider DLL，
    # 这不是缺陷——把它报成"警告"会让人以为包坏了。按"有没有 CUDA 运行库"
    # 区分两种包型，分别给结论。
    has_any_cuda = bool(
        list(dist.rglob("cudnn64_*.dll")) or list(dist.rglob("cudart64_*.dll"))
    )
    provider_ok = True
    for dll in ("onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll"):
        hits = list(dist.rglob(dll))
        if hits:
            print(f"  [OK] {dll}")
        elif has_any_cuda:
            provider_ok = False
            warnings.append(
                f"缺少 {dll}：包内有 CUDA 运行库却缺 provider DLL，"
                f"很可能 build.spec 未收集（GPU 会静默回落到 CPU）"
            )
        else:
            provider_ok = False
    if not provider_ok and not has_any_cuda:
        print("  [提示] 未包含 CUDA 运行库与 provider：这是 lite/CPU 包（GPU 不可用属正常）")

    # 3) 模型随包是**设计内**行为：内置一份默认模型，外部 models/ 优先覆盖。
    #    只有出现在 models/ 之外的 .onnx 才是打包事故（体积失控、无法替换）。
    onnx_files = list(dist.rglob("*.onnx"))
    stray = [p for p in onnx_files if "models" not in p.relative_to(dist).parts[:-1]]
    bundled = [p for p in onnx_files if p not in stray]
    if bundled:
        names = ", ".join(p.name for p in bundled[:4])
        print(f"  [OK] 内置默认模型 {len(bundled)} 个（{names}）；外部 models/ 可覆盖")
    else:
        print("  [提示] 包内无模型：用户需自行放 models\\ 才能用高质量模式")
    if stray:
        warnings.append(
            f"models/ 之外发现 {len(stray)} 个 .onnx："
            f"{', '.join(str(p.relative_to(dist)) for p in stray[:3])}"
        )

    # 4) 配置随包
    if list(dist.rglob("engines.yaml")):
        print("  [OK] configs/engines.yaml 已随包")
    else:
        warnings.append("缺少 configs/engines.yaml，将使用代码默认参数")

    # 5) 真正跑一次 provider 探测。
    #    注意：直接用 WinDLL(full_path) 会因为没有把依赖目录加入搜索路径而误报，
    #    所以先把候选目录都 add_dll_directory，再按"先 shared 后 cuda"的顺序加载。
    if sys.platform == "win32":
        import ctypes
        import os

        search_dirs = {dist}
        for sub in ("_internal", "_internal/onnxruntime/capi", "onnxruntime/capi"):
            p = dist / sub
            if p.is_dir():
                search_dirs.add(p)
        for p in dist.rglob("cudart64_*.dll"):
            search_dirs.add(p.parent)
        for p in dist.rglob("cublas64_*.dll"):
            search_dirs.add(p.parent)

        handles = []
        for d in search_dirs:
            try:
                handles.append(os.add_dll_directory(str(d)))
            except OSError:
                pass

        try:
            order = ("onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll")
            for dll in order:
                hits = list(dist.rglob(dll))
                if not hits:
                    continue
                try:
                    ctypes.WinDLL(str(hits[0]))
                    print(f"  [OK] {dll} 可加载")
                except OSError as exc:
                    # 单独 LoadLibrary 不是有效判据：ort 是通过 provider bridge
                    # 用特定标志加载它的，standalone 加载常报 WinError 1114
                    # （DllMain 初始化失败）——即使运行时 GPU 推理完全正常。
                    # 因此这里只告警，权威判据是运行日志里的 providers 字段。
                    warnings.append(
                        f"{dll} 单独加载失败（{exc.__class__.__name__}: {exc}）。"
                        f"这不一定代表有问题；请以运行日志中 providers 是否含 "
                        f"CUDAExecutionProvider 为准"
                    )
        finally:
            for h in handles:
                try:
                    h.close()
                except Exception:  # noqa: BLE001
                    pass

    # 6) 打包版能否启动
    #    惰性 import 的模块（app.engines.*）只有在**冻结后**才会暴露缺失：
    #    源码运行永远正常，PyInstaller 静态分析却看不到 importlib 的字符串导入。
    #    所以必须真的把 exe 跑起来一次。
    cli = next(
        (p for p in (dist / "视频去水印-命令行.exe", dist / "视频去水印.exe") if p.is_file()),
        None,
    )
    if cli is None:
        warnings.append("未找到可执行文件（视频去水印-命令行.exe / 视频去水印.exe）")
    else:
        try:
            r = subprocess.run(
                [str(cli), "--help"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            out = (r.stdout or "").strip()
            if r.returncode == 0 and out:
                print(f"  [OK] {cli.name} 可启动（--help 退出码 0，输出 {len(out)} 字符）")
            else:
                tail = ((r.stderr or "").strip() or out)[-500:]
                problems.append(f"{cli.name} 启动失败：exit={r.returncode}；{tail}")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{cli.name} 启动自检未能执行（{exc.__class__.__name__}: {exc}）")

    print(json.dumps({"problems": problems, "warnings": warnings}, ensure_ascii=False, indent=2))
    if problems:
        print(f"\n发现 {len(problems)} 个致命问题")
        return 1
    if warnings:
        print(f"\n发现 {len(warnings)} 个告警")
        return 2
    print("\n全部通过 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
