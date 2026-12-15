from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing

import grpc

from google.protobuf.duration_pb2 import Duration
from qwen_asr.inferencers.pipeline import ASRPipeline
from qwen_asr.inferencers.soft_prompt import select_prompt
from qwen_asr.servicer.capacity import RequestCapacity
from qwen_asr.engines.errors import EngineCapacityExceeded, EngineUnavailable
from qwen_asr.inferencers.errors import ASROutputLimitExceeded
from qwen_asr.protos.asr.ux_speech_pb2 import (
    SpeechRecognitionAlternative,
    StreamingRecognizeResponse,
    StreamingRecognizeRequest,
    StreamingRecognitionConfig,
    StreamingRecognitionResult,
    WordInfo,
)
from qwen_asr.protos.asr.ux_speech_pb2_grpc import UxSpeechServicer

logger = logging.getLogger(__name__)


class ASRServicer(UxSpeechServicer):
    """
    将流式 RPC 按一次性离线 ASR 请求处理。

    客户端仍使用流式协议，但服务端只读取配置消息后的第一段音频，
    并将其视为完整音频。返回一次最终结果后结束 RPC。
    """

    def __init__(
        self,
        inferencer: ASRPipeline,
        default_context: str = "",
        max_concurrent_requests: int = 32,
        request_timeout: float = 180,
        *, capacity: RequestCapacity | None = None, soft_prompt_names: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__()
        self.default_context = default_context
        self.soft_prompt_names = soft_prompt_names
        self.inferencer = inferencer
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be positive")
        self.capacity = capacity or RequestCapacity(max_concurrent_requests)
        self.max_concurrent_requests = self.capacity.limit
        if request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        self.request_timeout = request_timeout

    @property
    def active_requests(self):
        return self.capacity.active

    def close(self) -> None:
        return None

    async def StreamingRecognize(
        self,
        request_iterator: AsyncIterator[StreamingRecognizeRequest],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[StreamingRecognizeResponse]:
        if not self.capacity.acquire():
            logger.warning("RPC capacity reached: inflight=%d", self.active_requests)
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "Concurrent RPC limit exceeded")
            return
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        expired = False
        expiration = None
        timer = None

        async def abort_expired():
            try:
                # 即使 RPC task 正在等待网络写入，也先固定公开的超时状态。
                await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "ASR request deadline exceeded")
            finally:
                task.cancel()

        def expire():
            nonlocal expired, expiration
            expired = True
            expiration = asyncio.create_task(abort_expired())
            expiration.add_done_callback(lambda done: None if done.cancelled() else done.exception())

        try:
            timeout = self.request_timeout
            remaining = getattr(context, "time_remaining", lambda: None)()
            if remaining is not None:
                timeout = min(timeout, max(0, remaining))
            if timeout <= 0:
                await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "ASR request deadline exceeded")
                return
            # 每个 RPC 一个单调时钟定时器，不为每个 token 创建 Task。
            timer = loop.call_at(loop.time() + timeout, expire)
            stream = self._recognize(request_iterator, context)
            async with aclosing(stream):
                async for response in stream:
                    yield response
        except asyncio.CancelledError:
            if not expired:
                raise
            logger.warning("RPC deadline exceeded")
            await asyncio.shield(expiration)
        finally:
            if timer is not None:
                timer.cancel()
            self.capacity.release()

    async def _recognize(
        self,
        request_iterator: AsyncIterator[StreamingRecognizeRequest],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[StreamingRecognizeResponse]:
        """按一次性 ASR 请求处理单个 StreamingRecognize RPC 调用。"""
        # 加载会话配置，无有效配置则直接退出，有则解析
        streaming_config = await self._load_streaming_config(
            request_iterator=request_iterator,
            context=context,
        )
        if streaming_config is None:
            return

        hotwords = streaming_config.config.hotwords
        try:
            soft_prompt = select_prompt(hotwords[0], self.soft_prompt_names) if hotwords else None
        except ValueError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            return
        logger.info("UxSpeech StreamingRecognize soft_prompt=%r", soft_prompt)
        request_context = self._resolve_context(
            self.default_context, hotwords[1:] if soft_prompt is not None else hotwords,
        )
        audio_bytes = await self._load_audio_content(
            request_iterator=request_iterator,
            context=context,
        )
        if audio_bytes is None:
            return
        try:
            stream = self.inferencer.infer(
                audio_bytes=audio_bytes,
                sample_rate=streaming_config.config.sample_rate_hertz,
                language_code=streaming_config.config.language_code,
                interim_results=streaming_config.interim_results,
                context=request_context,
                **({"soft_prompt": soft_prompt} if soft_prompt is not None else {}),
            )
            async with aclosing(stream):
                async for transcript, delta, is_final in stream:
                    # 客户端断开后停止继续推送识别结果。
                    if not self._context_is_active(context):
                        logger.info("Client disconnected; stopping response stream.")
                        break
                    yield self._make_response(
                        transcript,
                        is_final=is_final,
                        word=delta,
                    )
        except asyncio.CancelledError:
            logger.info("StreamingRecognize interrupted.")
            raise
        except ASROutputLimitExceeded as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        except EngineCapacityExceeded as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        except EngineUnavailable as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except TimeoutError as exc:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, str(exc))
        except ValueError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:
            logger.error("Inference failed: %s", exc, exc_info=True)
            await context.abort(
                grpc.StatusCode.INTERNAL,
                "Inference failed",
            )
            return

    @staticmethod
    async def _load_streaming_config(
        request_iterator: AsyncIterator[StreamingRecognizeRequest],
        context: grpc.aio.ServicerContext,
    ) -> StreamingRecognitionConfig | None:
        """读取并校验第一条 streaming_config 请求。"""
        config_request = await anext(request_iterator, None)
        if (
            config_request is None
            or config_request.WhichOneof("streaming_request") != "streaming_config"
        ):
            logger.error("First message must contain streaming_config, aborting RPC.")
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "First message must contain streaming_config.",
            )
            return None
        return config_request.streaming_config

    @staticmethod
    async def _load_audio_content(
        request_iterator: AsyncIterator[StreamingRecognizeRequest],
        context: grpc.aio.ServicerContext,
    ) -> bytes | None:
        """读取并校验唯一的 audio_content 请求。"""
        audio_request = await anext(request_iterator, None)
        if (
            audio_request is None
            or audio_request.WhichOneof("streaming_request") != "audio_content"
        ):
            logger.error("Second message must contain audio_content, aborting RPC.")
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "Second message must contain audio_content.",
            )
            return None

        extra_request = await anext(request_iterator, None)
        if extra_request is not None:
            logger.error("Only one audio_content message is supported, aborting RPC.")
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "Only a single audio_content message is supported.",
            )
            return None
        return audio_request.audio_content

    @staticmethod
    def _context_is_active(context: grpc.aio.ServicerContext) -> bool:
        cancelled = getattr(context, "cancelled", None)
        if callable(cancelled):
            try:
                return not bool(cancelled())
            except Exception:
                logger.debug("Failed to query context.cancelled()", exc_info=True)

        is_active = getattr(context, "is_active", None)
        if callable(is_active):
            try:
                return bool(is_active())
            except Exception:
                logger.debug("Failed to query context.is_active()", exc_info=True)

        return True

    @staticmethod
    def _resolve_context(default_context: str, hotwords) -> str:
        """按会话热词优先、系统上下文兜底的规则生成模型 context。"""
        hotword_context = " ".join(
            word for word in (str(item).strip() for item in hotwords) if word
        )
        if hotword_context:
            return hotword_context
        return default_context or ""

    @staticmethod
    def _make_response(
        transcript: str, is_final: bool, word: str = ""
    ) -> StreamingRecognizeResponse:
        """构造只包含一个识别结果的 ``StreamingRecognizeResponse``。"""
        return StreamingRecognizeResponse(
            results=[
                StreamingRecognitionResult(
                    alternative=SpeechRecognitionAlternative(
                        transcript=transcript,
                        words=[
                            WordInfo(
                                word=word,
                                start_time=Duration(seconds=0, nanos=0),
                                end_time=Duration(seconds=0, nanos=0),
                            )
                        ],
                    ),
                    is_final=is_final,
                )
            ]
        )
