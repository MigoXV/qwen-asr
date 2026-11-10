"""测试按实际安装的运行栈选择，避免 310P 和 910B 测试互相加载。"""
from importlib.metadata import PackageNotFoundError, version


def has_ascend_runtime(series: str) -> bool:
    try:
        return version('vllm-ascend').split('+')[0].startswith(series + '.')
    except PackageNotFoundError:
        return False
