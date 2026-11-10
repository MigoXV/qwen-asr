"""引擎可用性与容量错误。"""


class EngineUnavailable(RuntimeError):
    """推理引擎不可用或执行资源已失效。"""


class EngineCapacityExceeded(RuntimeError):
    """推理或 CPU 预处理的有界容量已满。"""
