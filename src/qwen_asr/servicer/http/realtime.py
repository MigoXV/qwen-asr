"""WebSocket 负责握手、JSON/Base64 和 AHA 扩展协商。"""

import asyncio
import base64
import json

from aiohttp import web, WSMsgType, WSCloseCode

from qwen_asr.servicer.realtime.session import RealtimeSession
from qwen_asr.vad.protocol import EngineError
from .errors import RequestError


async def client_events(socket, session):
    async for message in socket:
        event_id = None
        try:
            if message.type != WSMsgType.TEXT:
                raise ValueError("Expected a JSON text frame")
            event = json.loads(message.data)
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                raise ValueError("Expected an event with a string type")
            if "event_id" in event and not isinstance(event["event_id"], str):
                raise ValueError("Invalid event_id")
            event_id = event.get("event_id")
            if event["type"] == "input_audio_buffer.append":
                audio = event.get("audio")
                if not isinstance(audio, str):
                    raise ValueError("Expected base64 audio")
                event["audio"] = base64.b64decode(audio, validate=True)
        except (ValueError, RecursionError) as exc:
            await session.error("invalid_request", str(exc), event_id)
            continue
        yield event
    # WS 关闭后无法再接收结果，不能走 gRPC 半关闭时的隐式提交。
    raise ConnectionResetError("WebSocket closed")


class RealtimeWebSocket:
    def __init__(self, resources):
        self.resources = resources
        self.sockets = set()

    async def shutdown(self, app):
        await asyncio.gather(*(ws.close(code=WSCloseCode.GOING_AWAY) for ws in tuple(self.sockets)))

    async def connect(self, request):
        params = request.query
        if (params.get("intent") != "transcription" or params.get("x_aha", "v1") != "v1"
                or params.get("diagnostics", "false") != "false"
                or set(params) - {"intent", "x_aha", "diagnostics"} or len(params) != len(set(params))):
            return RequestError("Expected transcription intent and optional x_aha=v1").response()
        extensions = "x_aha" in params
        socket = web.WebSocketResponse(compress=False, max_msg_size=6 * 1024 * 1024)
        if not socket.can_prepare(request).ok:
            return RequestError("Expected a WebSocket upgrade").response()
        if not self.resources.sessions.acquire():
            return RequestError("Realtime session capacity reached", status=429,
                                code="resource_exhausted").response()

        async def write(event):
            if extensions or not event["type"].startswith("x_aha."):
                await socket.send_json(event)

        try:
            await socket.prepare(request)
            self.sockets.add(socket)
            session = RealtimeSession(self.resources, write, allow_soft_prompt=True)
            try:
                await session.run(client_events(socket, session))
            except EngineError:
                await socket.close(code=WSCloseCode.INTERNAL_ERROR, message=b"VAD unavailable")
            except ConnectionError:
                pass
        finally:
            self.resources.sessions.release()
            self.sockets.discard(socket)
            await socket.close()
        return socket
