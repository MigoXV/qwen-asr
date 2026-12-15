"""在发送 HTTP 响应头前使用统一的 OpenAI 错误对象。"""

from aiohttp import web


class RequestError(ValueError):
    def __init__(self, message, param=None, *, status=400, code="invalid_request"):
        super().__init__(message)
        self.param = param
        self.status = status
        self.code = code

    def detail(self):
        kind = "invalid_request_error"
        if self.status == 429:
            kind = "rate_limit_error"
        elif self.status >= 500:
            kind = "server_error"
        return dict(type=kind, message=str(self), param=self.param, code=self.code)

    def response(self):
        return web.json_response({"error": self.detail()}, status=self.status)
