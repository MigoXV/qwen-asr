# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator
from typing import Any, Dict
from uuid import uuid4

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.sampling_params import RequestOutputKind

from qwen_asr.configs import EngineConfig
from qwen_asr.engines.base import GenerationChunk
from qwen_asr.engines.errors import EngineUnavailable

logger = logging.getLogger(__name__)


class VLLMEngine:
    """持有 vLLM 引擎与采样参数，负责生成、取消和关闭。"""

    def __init__(
        self,
        model: Any,
        sampling_params: Any,
    ):
        self.model = model
        self.sampling_params = sampling_params
        self._closed = False
        self._close_task = None
        self._requests: set[str] = set()

    @classmethod
    def load(cls, config: EngineConfig) -> "VLLMEngine":
        # 不猜测、不丢弃参数；不同版本真正不支持的参数在创建模型前报错。
        params = inspect.signature(AsyncEngineArgs).parameters
        unsupported = set(config.arguments) - set(params)
        if unsupported:
            raise ValueError(f"Unsupported AsyncEngineArgs: {sorted(unsupported)}")
        args = AsyncEngineArgs(model=config.model, **config.arguments)
        sampling = SamplingParams(temperature=0.0, max_tokens=config.max_new_tokens)
        return cls(AsyncLLMEngine.from_engine_args(args), sampling)

    async def wait_failure(self) -> None:
        while not self._closed:
            if self.errored:
                raise EngineUnavailable("vLLM engine failed")
            await asyncio.sleep(.1)

    async def aclose(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._shutdown())
        await asyncio.shield(self._close_task)

    async def _shutdown(self) -> None:
        try:
            await asyncio.gather(*(self._abort_request(r) for r in tuple(self._requests)),
                                 return_exceptions=True)
        finally:
            shutdown = getattr(self.model, "shutdown", None)
            if shutdown is None:
                shutdown = getattr(self.model, "shutdown_background_loop", None)
            if shutdown is None:
                raise RuntimeError("vLLM engine has no supported shutdown API")
            result = shutdown()
            if inspect.isawaitable(result):
                await result

    @property
    def errored(self) -> bool:
        return bool(getattr(self.model, "errored", False))

    async def _abort_request(self, request_id: str) -> None:
        # 兼容不同 vLLM 版本的 abort 调用签名。
        abort = getattr(self.model, "abort", None)
        if abort is None:
            raise RuntimeError("vLLM engine has no abort API")
        result = abort(request_id)
        if inspect.isawaitable(result):
            await result

    async def generate_stream(
        self, inp: Dict[str, Any]
    ) -> AsyncIterator[GenerationChunk]:
        if self._closed or self.errored:
            raise EngineUnavailable("vLLM engine is unavailable")
        # 每个请求使用独立 ID，方便取消时精确 abort。
        request_id = uuid4().hex
        sampling_params = (
            self.sampling_params.clone()
            if hasattr(self.sampling_params, "clone")
            else self.sampling_params
        )
        sampling_params.output_kind = RequestOutputKind.DELTA
        finished = False
        self._requests.add(request_id)
        try:
            # DELTA 模式保证每次只返回新增文本，避免在长请求中保留累计副本。
            async for out in self.model.generate(
                inp,
                sampling_params,
                request_id=request_id,
            ):
                if not out.outputs:
                    continue

                completion = out.outputs[0]
                delta_text = completion.text or ""
                token_ids = tuple(completion.token_ids)
                if delta_text or token_ids:
                    yield GenerationChunk(delta_text, token_ids)
            finished = True
        except asyncio.CancelledError:
            logger.warning(
                "Streaming inference interrupted, aborting request %s", request_id
            )
            raise
        except Exception as exc:
            if self.errored:
                raise EngineUnavailable("vLLM engine failed") from exc
            logger.warning(
                "Streaming inference failed, aborting request %s", request_id
            )
            raise
        finally:
            try:
                if not finished:
                    await self._abort_request(request_id)
            finally:
                self._requests.discard(request_id)
