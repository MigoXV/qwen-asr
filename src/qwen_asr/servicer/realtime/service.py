import grpc

from qwen_asr.protos.aha_grpc.v1.aha_realtime_pb2_grpc import AhaRealtimeServicer
from qwen_asr.vad.protocol import EngineError, ResourceExhaustedError
from . import codec
from .session import RealtimeSession


class RealtimeServicer(AhaRealtimeServicer):
    def __init__(self, resources):
        self.resources = resources

    async def Connect(self, request_iterator, context):
        params = {}
        for key, value in context.invocation_metadata():
            if key in ("model", "intent", "x_aha", "diagnostics"):
                if key in params:
                    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Duplicate metadata: {key}")
                params[key] = value
        if (params.get("intent") != "transcription" or "model" in params
                or params.get("x_aha", "v1") != "v1" or params.get("diagnostics", "false") != "false"):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Expected transcription intent and AHA v1")
        if not self.resources.sessions.acquire():
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "Realtime session capacity reached")

        async def write(event):
            await context.write(codec.encode_server_event(event))

        async def events():
            async for message in request_iterator:
                try:
                    yield codec.decode_client_event(message)
                except (ValueError, KeyError, TypeError) as exc:
                    await session.error("invalid_request", str(exc))

        try:
            session = RealtimeSession(self.resources, write)
            await session.run(events())
        except ResourceExhaustedError as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        except EngineError as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        finally:
            self.resources.sessions.release()
