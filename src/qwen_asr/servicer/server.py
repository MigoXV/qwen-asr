"""gRPC 传输资源，不管理引擎或进程信号。"""

import logging

import grpc

from qwen_asr.configs import ServingConfig
from qwen_asr.inferencers.pipeline import ASRPipeline
from qwen_asr.protos.asr.ux_speech_pb2_grpc import add_UxSpeechServicer_to_server
from qwen_asr.protos.aha_grpc.v1.aha_realtime_pb2_grpc import add_AhaRealtimeServicer_to_server
from qwen_asr.servicer.model_catalog import model_catalog
from qwen_asr.servicer.realtime.service import RealtimeServicer
from qwen_asr.servicer.servicer import ASRServicer

logger = logging.getLogger(__name__)


class GRPCServer:
    def __init__(self, pipeline: ASRPipeline, config: ServingConfig, vad):
        self.config = config
        self._closed = False
        self.server = grpc.aio.server(options=[
            ("grpc.so_reuseport", 0), ("grpc.max_receive_message_length", 4 * 1024 * 1024),
            ("grpc.max_send_message_length", 4 * 1024 * 1024)])
        self.servicer = ASRServicer(pipeline, default_context=config.context,
                                   max_concurrent_requests=config.max_inflight,
                                   request_timeout=config.request_timeout)
        add_UxSpeechServicer_to_server(self.servicer, self.server)
        self.models = model_catalog(vad.detectors)
        realtime = RealtimeServicer(vad, pipeline, self.servicer.capacity, config, self.models)
        add_AhaRealtimeServicer_to_server(realtime, self.server)

    async def start(self) -> None:
        if not self.server.add_insecure_port(f"[::]:{self.config.port}"):
            raise RuntimeError(f"Cannot bind port {self.config.port}")
        await self.server.start()
        logger.info("gRPC server listening on port %d", self.config.port)

    async def wait_closed(self) -> None:
        await self.server.wait_for_termination()

    async def aclose(self) -> None:
        if not self._closed:
            await self.server.stop(grace=self.config.shutdown_grace)
            self._closed = True
