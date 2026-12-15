"""同一份最终文本及增量，分别封装为三种 HTTP 响应。"""

import json
import time
from uuid import uuid4

from aiohttp import web


class Output:
    def __init__(self, kind):
        self.kind = kind
        self.model = None
        self.created = int(time.time())
        self.identifier = ("chatcmpl-" if kind == "chat" else "resp_") + uuid4().hex
        self.item_id = "msg_" + uuid4().hex
        self.sequence = 0
        self.stream = None

    def _chat(self, **choice):
        return dict(id=self.identifier, model=self.model, created=self.created,
                    object="chat.completion.chunk" if self.stream is not None else "chat.completion",
                    choices=[dict(index=0, **choice)])

    @staticmethod
    def _part(text):
        return dict(type="output_text", text=text, annotations=[])

    def _item(self, text=None):
        return dict(type="message", role="assistant", id=self.item_id,
                    status="in_progress" if text is None else "completed",
                    content=[] if text is None else [self._part(text)])

    def _response(self, status, text=None, error=None):
        return dict(id=self.identifier, object="response", model=self.model, created_at=self.created,
                    status=status, output=[] if text is None else [self._item(text)],
                    parallel_tool_calls=False, tool_choice="none", tools=[], store=False, error=error)

    def result(self, text, response_format):
        if response_format == "text":
            return web.Response(text=text)
        if self.kind == "chat":
            body = self._chat(message={"role": "assistant", "content": text}, finish_reason="stop")
        elif self.kind == "responses":
            body = self._response("completed", text)
        else:
            body = {"text": text}
        return web.json_response(body)

    async def _send(self, data, event=None):
        prefix = f"event: {event}\n" if event else ""
        value = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        await self.stream.write(f"{prefix}data: {value}\n\n".encode())

    async def _event(self, name, **fields):
        await self._send(dict(type=name, sequence_number=self.sequence, **fields), name)
        self.sequence += 1

    async def start(self, request):
        response = web.StreamResponse(headers={
            "Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })
        await response.prepare(request)
        self.stream = response
        if self.kind == "chat":
            await self._send(self._chat(delta={"role": "assistant", "content": ""}, finish_reason=None))
        elif self.kind == "responses":
            await self._event("response.created", response=self._response("in_progress"))
            await self._event("response.in_progress", response=self._response("in_progress"))
            await self._event("response.output_item.added", output_index=0, item=self._item())
            await self._event("response.content_part.added", output_index=0, item_id=self.item_id,
                              content_index=0, part=self._part(""))

    async def delta(self, text):
        if self.kind == "chat":
            await self._send(self._chat(delta={"content": text}, finish_reason=None))
        elif self.kind == "responses":
            await self._event("response.output_text.delta", output_index=0, item_id=self.item_id,
                              content_index=0, delta=text, logprobs=[])
        else:
            await self._send({"type": "transcript.text.delta", "delta": text}, "transcript.text.delta")

    async def finish(self, text):
        if self.kind == "chat":
            await self._send(self._chat(delta={}, finish_reason="stop"))
            await self.stream.write(b"data: [DONE]\n\n")
        elif self.kind == "responses":
            await self._event("response.output_text.done", output_index=0, item_id=self.item_id,
                              content_index=0, text=text, logprobs=[])
            await self._event("response.content_part.done", output_index=0, item_id=self.item_id,
                              content_index=0, part=self._part(text))
            await self._event("response.output_item.done", output_index=0, item=self._item(text))
            await self._event("response.completed", response=self._response("completed", text))
        else:
            await self._send({"type": "transcript.text.done", "text": text}, "transcript.text.done")
        await self.stream.write_eof()

    async def fail(self, error):
        if self.kind == "responses":
            await self._event("response.failed", response=self._response(
                "failed", error={"code": error.code, "message": str(error)}))
        else:
            await self._send({"error": error.detail()}, "error")
        await self.stream.write_eof()
