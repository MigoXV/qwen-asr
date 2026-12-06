class RequestCapacity:
    """单个 asyncio loop 上共享的 ASR 请求配额。"""
    def __init__(self, limit):
        self.limit = limit
        self.active = 0

    def acquire(self):
        if self.active >= self.limit:
            return False
        self.active += 1
        return True

    def release(self):
        self.active -= 1
