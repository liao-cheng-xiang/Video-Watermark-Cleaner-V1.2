"""测试临时目录管理：跑完自动清理，不再往项目根目录堆残骸。

背景
----
测试里到处用 `tempfile.mkdtemp(prefix="vwc_test_")` 建临时目录。这些目录默认
落在**当前工作目录**（也就是项目根目录），而且测试从不清除——跑几十次之后，
项目根目录里就堆了上百个 `vwc_test_xxxx` 空目录。

更糟的是"测试失败"的情况：目录建好了、文件还没写就抛异常，
于是留下一堆**完全空**的目录，看起来像软件本身产生了垃圾。

做法
----
把 `tempfile.mkdtemp` 包一层：记录下来，进程退出时统一删掉。
对测试代码是透明的——它们照常调用 `tempfile.mkdtemp(...)`，不需要改。

注意这里**不**覆盖 `tempfile.tempdir`：`test_pipeline.test_broken_temp_dir`
需要真的去操纵 TEMP 环境变量来验证降级逻辑，覆盖它会破坏那个测试。
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
import uuid
from pathlib import Path

_created: list[str] = []
_installed = False


def _cleanup() -> None:
    for path in _created:
        shutil.rmtree(path, ignore_errors=True)
    _created.clear()


def _mkdtemp(suffix: str | None = None, prefix: str | None = None,
             dir: str | None = None) -> str:
    """建临时目录，但**不**用 0o700。

    为什么不用 tempfile.mkdtemp
    -----------------------------
    它在 Windows 上以 mode=0o700 调 mkdir，NTFS 据此写一条
    "仅当前账户可访问"的显式 DACL。测试在受限沙箱里跑时，建出来的
    目录连自己都进不去（WinError 5），于是 cv2.imwrite / VideoWriter /
    嵌套 mkdir 全部失败——测试红了，但和被测代码毫无关系。

    这里改用普通目录：继承父目录的权限，父目录能写子目录就能写。
    随机名、suffix/prefix/dir 语义都与 mkdtemp 一致，测试代码无感。
    """
    base = Path(dir) if dir is not None else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    for _ in range(200):
        path = base / f"{prefix or 'tmp'}{uuid.uuid4().hex[:10]}{suffix or ''}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return str(path)
    raise FileExistsError(f"无法在 {base} 下创建临时目录（名字连续冲突）")


def install() -> None:
    """安装自动清理（幂等，重复调用无副作用）。"""
    global _installed
    if _installed:
        return
    _installed = True

    def mkdtemp(suffix: str | None = None, prefix: str | None = None,
                dir: str | None = None) -> str:
        path = _mkdtemp(suffix, prefix, dir)
        _created.append(path)
        return path

    tempfile.mkdtemp = mkdtemp          # type: ignore[assignment]
    atexit.register(_cleanup)
