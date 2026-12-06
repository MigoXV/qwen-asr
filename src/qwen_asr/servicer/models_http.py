"""供客户端发现已就绪的转写模型。"""

import logging
import time

from aiohttp import web

logger = logging.getLogger(__name__)


class ModelsHTTPServer:
    def __init__(self, models, shutdown_grace):
        created = int(time.time())
        document = {
            "object": "list",
            "data": [
                {"id": name, "object": "model", "created": created, "owned_by": "qwen-asr"}
                for name in models
            ],
        }

        async def list_models(_request):
            return web.json_response(document)

        app = web.Application()
        app.router.add_get("/v1/models", list_models)
        self._runner = web.AppRunner(app, shutdown_timeout=shutdown_grace, access_log=None)

    async def start(self, port):
        await self._runner.setup()
        site = web.TCPSite(self._runner, "0.0.0.0", port)
        try:
            await site.start()
        except OSError as exc:
            raise RuntimeError(f"Cannot bind models HTTP port {port}: {exc}") from exc
        bound_port = self._runner.addresses[0][1]
        logger.info("Models HTTP server listening on port %d", bound_port)
        return bound_port

    async def aclose(self):
        if self._runner is not None:
            runner, self._runner = self._runner, None
            await runner.cleanup()
