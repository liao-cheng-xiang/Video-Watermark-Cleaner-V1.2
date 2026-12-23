"""全局配置与路径工具。

设计要点：
- 打包成 exe（PyInstaller）后，资源路径与可写路径必须分开处理：
  * 只读资源（图标、内置模型）来自 sys._MEIPASS 或 exe 同级目录；
  * 可写数据（日志、缓存）放到 %LOCALAPPDATA%。
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path

APP_ID = "VideoWatermarkCleaner"
APP_NAME_CN = "视频去水印小工具"
APP_VERSION = "1.3.0"
ORG_NAME = "LocalTools"

#: 作者联系方式（界面「关于」与随包说明里展示；公开仓库里同样可见）
AUTHOR_EMAIL = "2481934861@qq.com"

#: 支持导入的容器格式
SUPPORTED_VIDEO_EXTS = {
    ".mp4", ".mov", ".avi", ".mkv", ".m4v", ".flv", ".wmv", ".ts", ".webm", ".mpg", ".mpeg",
}

#: 支持的模型文件
SUPPORTED_MODEL_EXTS = {".onnx", ".pt", ".pth", ".engine"}

#: 导出时可选的 H.264 编码器（按优先级从高到低）
ENCODER_CHOICES = [
    ("auto", "自动（优先硬件，失败回退 CPU）"),
    ("libx264", "CPU · libx264（兼容性最好）"),
    ("h264_nvenc", "NVIDIA · h264_nvenc"),
    ("hevc_nvenc", "NVIDIA · hevc_nvenc（H.265，体积更小）"),
    ("h264_qsv", "Intel · h264_qsv"),
    ("h264_amf", "AMD · h264_amf"),
    ("libx265", "CPU · libx265（H.265）"),
]


def app_root() -> Path:
    """返回“应用根目录”。

    - 源码运行：项目根目录（app/ 的上一级）
    - PyInstaller 冻结：exe 所在目录
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_root() -> Path:
    """PyInstaller onefile 解包目录；源码运行时等于 app_root()。"""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return app_root()


def resource_path(*parts: str) -> Path:
    """只读资源路径（先找解包目录，再找项目根目录）。"""
    cand = bundle_root().joinpath(*parts)
    if cand.exists():
        return cand
    return app_root().joinpath(*parts)


def model_search_dirs() -> list[Path]:
    """可能存放 AI 模型的目录，按优先级排列。

    - 源码运行：项目根目录下的 models\\
    - 打包运行：exe 同级目录下的 models\\（用户可自行往里放模型），
      以及 PyInstaller 解包目录里的 models\\（build.spec 打进包的那份）

    顺序很重要：**用户自己放的模型优先于包里内置的**，
    这样换模型不用重新打包。
    """
    dirs: list[Path] = []
    for base in (app_root(), bundle_root()):
        d = base / "models"
        if d not in dirs:
            dirs.append(d)
    return dirs


def models_dir(create: bool = True) -> Path:
    """返回"当前该用哪个模型目录"。

    优先选已经有 .onnx 的那个；都没有就返回 exe 同级目录下的 models\\
    （并创建它，方便用户直接往里放模型）。
    """
    dirs = model_search_dirs()
    for d in dirs:
        try:
            if d.is_dir() and any(d.glob("*.onnx")):
                return d
        except OSError:
            continue
    primary = dirs[0]
    if create:
        primary.mkdir(parents=True, exist_ok=True)
    return primary


def find_model(names: tuple[str, ...] = ("lama_fp32.onnx", "lama.onnx", "big-lama.onnx")) -> Path | None:
    """在所有候选目录里按顺序找模型文件；找不到返回 None。"""
    for d in model_search_dirs():
        for name in names:
            cand = d / name
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
    return None


def user_data_dir() -> Path:
    """可写数据目录：%LOCALAPPDATA%\\VideoWatermarkCleaner。"""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or tempfile.gettempdir()
    d = Path(base) / APP_ID
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_temp_dir(prefix: str = "vwc_", dir: str | os.PathLike | None = None) -> Path:
    """创建一个临时工作目录（调用方负责清理）。

    为什么不用 `tempfile.mkdtemp`
    --------------------------------
    它在 Windows 上按 0o700 建目录，NTFS 会把该模式落成一条
    "仅当前账户可访问"的显式 DACL。本程序要把工作目录的路径交给
    别的进程去写：FFmpeg、推理 worker、外部仓库脚本。只要它们的
    安全上下文与主进程不完全相同（受限令牌、低完整性级别、
    以服务账户运行、被安全软件代理启动），往里写就报
    `WinError 5 拒绝访问`，而且现场看起来像是"磁盘满了/没权限"。

    这里改用普通目录：继承父目录的权限与完整性标签，父目录能写，
    子目录就能被同一批协作者写。目录名仍然随机，语义与 mkdtemp 一致。
    """
    base = Path(dir) if dir is not None else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    for _ in range(200):
        path = base / f"{prefix}{uuid.uuid4().hex[:10]}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"无法在 {base} 下创建临时目录（名字连续冲突）")


def is_dir_writable(path: str | os.PathLike | None) -> bool:
    """实际试写一下，判断目录能不能写。

    不能用 `os.access()`：它在 Windows 上只反映只读属性，判断不出
    ACL / 受控文件夹访问 / 需要管理员权限这些真实情况。
    直接建一个临时文件再删掉最可靠。
    """
    if not path:
        return False
    d = Path(path)
    try:
        if not d.is_dir():
            return False
        probe = d / f".vwc_write_probe_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


def writable_output_dir(src: str | os.PathLike) -> tuple[Path, str]:
    """挑一个"能写出结果"的目录，返回 (目录, 说明)。

    优先级：源视频所在目录 → 用户"视频"文件夹 → 用户"文档"文件夹 →
    %LOCALAPPDATA%\\VideoWatermarkCleaner\\output。

    为什么需要它：源视频可能在只读介质上（光盘、写保护的 SD 卡、只读共享），
    也可能在 `C:\\Program Files` 这类需要管理员权限的位置。此时把输出默认到
    源目录，用户一按开始就报"权限不足"，而且看不懂为什么——明明是自己的电脑、
    自己的文件。
    """
    src_dir = Path(src).resolve().parent
    if is_dir_writable(src_dir):
        return src_dir, ""

    home = Path(os.environ.get("USERPROFILE") or Path.home())
    for name, folder in (
        ("视频", home / "Videos"),
        ("文档", home / "Documents"),
    ):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if is_dir_writable(folder):
            return folder, (
                f"源视频所在目录不可写（{src_dir}），已把输出改到{name}：{folder}"
            )

    # 最后的兜底：用户数据目录 → 系统临时目录。
    # 这一步必须绝不能抛异常，否则用户看到的就是一个莫名其妙的崩溃，
    # 而不是"换个地方存"。
    for label, cand in (
        ("用户数据目录", user_data_dir() / "output"),
        ("系统临时目录", Path(tempfile.gettempdir()) / "VideoWatermarkCleaner"),
    ):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if is_dir_writable(cand):
                return cand, f"未找到可写目录，输出将放到{label}：{cand}"
        except OSError:
            continue

    return src_dir, (
        f"警告：没找到任何可写的输出目录。请手动把「输出文件」"
        f"改成有写入权限的位置（当前默认：{src_dir}）"
    )


def default_output_root() -> Path:
    """软件自带的输出目录：**程序目录下的「输出」文件夹**。

    为什么放在程序内部而不是"原视频旁边"：
      · 原视频可能在只读介质、需要管理员权限的目录、只读共享上，
        往那儿写必然失败，而且用户看不懂为什么；
      · 放在程序内部，成片集中在同一个地方，好找、好管理。

    程序目录不可写时（例如被装到 Program Files），自动退回用户数据目录，
    保证永远有一个能用的落脚点。
    """
    for base, label in ((app_root(), "程序目录"), (user_data_dir(), "用户数据目录")):
        d = base / "输出"
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if is_dir_writable(d):
            return d
    # 最后兜底：系统临时目录（同样保证能写）
    d = Path(tempfile.gettempdir()) / "VideoWatermarkCleaner" / "输出"
    d.mkdir(parents=True, exist_ok=True)
    return d


def suggested_output_dir() -> str:
    """「输出文件夹」选择框的起始位置。"""
    return str(default_output_root())


def default_output_path(src: str | os.PathLike, *, safe_dir: bool = False) -> Path:
    """根据源文件推荐输出路径：<原名>_cleaned.mp4。

    默认落在软件自带的「输出」文件夹里（见 default_output_root）。
    safe_dir=True 时先探测可写性，不可写则换到别的目录
    （界面用它，避免用户一按开始就撞权限错误）。
    """
    p = Path(src)
    name = f"{p.stem}_cleaned.mp4"
    if safe_dir:
        folder, _note = writable_output_dir(src)
        return folder / name
    return default_output_root() / name


def is_supported_video(path: str | os.PathLike) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_VIDEO_EXTS
