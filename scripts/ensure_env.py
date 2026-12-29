"""
Python 环境自动切换模块

确保风控建模脚本运行在正确的 Anaconda 环境中。
如果当前不是 pypc 环境（或缺少 pyarrow），会自动 os.execl() 切换到 pypc。

用法：在每个入口脚本的最前面加上
    import ensure_env
即可自动完成环境切换。

Python environment auto-switching module.

Ensures risk-modeling scripts run in the correct Anaconda environment.
If the current environment is not pypc (or pyarrow is missing), it switches to pypc automatically via os.execl().

Usage: put an import of ensure_env at the very top of each entry script
to trigger the environment switch automatically.
"""

import os
import sys

PYPY_EXECUTABLE = os.environ.get(
    "PYPC_PYTHON", ""
)  # optional alternate interpreter / 可选的备用解释器


def _is_correct_env() -> bool:
    """检查当前是否已经在 pypc 环境中运行。

    Check whether we are already running in the pypc environment.
    """
    exe = sys.executable
    # 如果已经是目标环境，直接返回 True / If already in the target environment, return True directly
    if PYPY_EXECUTABLE and PYPY_EXECUTABLE in exe:
        return True
    # 如果 pyarrow 可用，也认为是正确的环境 / If pyarrow is available, also treat this as the correct environment
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        pass
    return False


def ensure_env() -> None:
    """
    确保运行在 pypc 环境中。如果不在，自动切换到 pypc 重新执行当前脚本。

    Ensure we run in the pypc environment; if not, switch to pypc and re-execute the current script automatically.
    """
    if _is_correct_env():
        return

    if not os.path.exists(PYPY_EXECUTABLE):
        print(f"[WARN] pypc Python 不存在: {PYPY_EXECUTABLE}")
        print("      请手动安装或使用正确的环境运行。")
        return

    # 切换到 pypc 环境重新执行当前脚本 / Switch to the pypc environment and re-execute the current script
    script = sys.argv[0]
    args = sys.argv[1:]

    print(f"[Env] Switching to pypc environment: {PYPY_EXECUTABLE}")

    # 用 os.execl 替换当前进程，不返回 / Replace the current process with os.execl; does not return
    os.execl(PYPY_EXECUTABLE, PYPY_EXECUTABLE, script, *args)


# 模块导入时自动执行检查 / Run the check automatically at module import time
ensure_env()
