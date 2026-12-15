"""OpenAI 兼容 HTTP 和 WebSocket 服务。"""

import logging
import ssl
import time

from aiohttp import web

from ..model_catalog import DEFAULT_MODEL

from .realtime import RealtimeWebSocket
from .transcription import TranscriptionHandler

logger = logging.getLogger(__name__)


class HTTPServer:
    def __init__(self, resources):
        self._tls = None
        if resources.config.http_certfile:
            self._tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            try:
                self._tls.load_cert_chain(resources.config.http_certfile, resources.config.http_keyfile)
            except OSError as exc:
                raise ValueError(f"Cannot load HTTP TLS certificate or key: {exc}") from exc
        created = int(time.time())
        document = {
            "object": "list",
            "data": [
                {"id": DEFAULT_MODEL, "object": "model", "created": created, "owned_by": "qwen-asr"}
            ],
        }

        async def list_models(_request):
            return web.json_response(document)

        app = web.Application()
        app.router.add_get("/v1/models", list_models)
        transcribe = TranscriptionHandler(resources)
        app.router.add_post("/v1/audio/transcriptions", transcribe.handle, name="transcriptions")
        app.router.add_post("/v1/chat/completions", transcribe.handle, name="chat")
        app.router.add_post("/v1/responses", transcribe.handle, name="responses")
        realtime = RealtimeWebSocket(resources)
        app.router.add_get("/v1/realtime", realtime.connect)
        app.on_shutdown.append(realtime.shutdown)
        self._runner = web.AppRunner(app, shutdown_timeout=resources.config.shutdown_grace,
                                     handler_cancellation=True, access_log=None)

    async def start(self, port):
        await self._runner.setup()
        site = web.TCPSite(self._runner, "0.0.0.0", port, ssl_context=self._tls)
        try:
            await site.start()
        except OSError as exc:
            raise RuntimeError(f"Cannot bind HTTP port {port}: {exc}") from exc
        bound_port = self._runner.addresses[0][1]
        logger.info("%s server listening on port %d", "HTTPS" if self._tls else "HTTP", bound_port)
        return bound_port

    async def aclose(self):
        if self._runner is not None:
            runner, self._runner = self._runner, None
            await runner.cleanup()
