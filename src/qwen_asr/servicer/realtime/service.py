import grpc

from qwen_asr.protos.aha_grpc.v1.aha_realtime_pb2_grpc import AhaRealtimeServicer
from qwen_asr.vad.protocol import EngineError, ResourceExhaustedError
from .session import RealtimeSession


class RealtimeServicer(AhaRealtimeServicer):
    def __init__(self, vad, pipeline, capacity, config, models):
        self.vad = vad
        self.pipeline = pipeline
        self.capacity = capacity
        self.config = config
        self.models = models
        self.sessions = 0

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
        if self.sessions >= self.vad.client.config.max_sessions:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "Realtime session capacity reached")
        self.sessions += 1
        try:
            session = RealtimeSession(self.vad, self.pipeline, self.capacity, self.config, self.models, context.write)
            await session.run(request_iterator)
        except ResourceExhaustedError as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        except EngineError as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        finally:
            self.sessions -= 1
