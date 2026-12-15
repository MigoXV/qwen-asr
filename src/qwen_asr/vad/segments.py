"""用 VAD 返回的已确认位置裁剪 PCM，实时连接和长录音共用同一套切分规则。"""

from dataclasses import dataclass

MAX_SECONDS = 20


@dataclass(frozen=True)
class Boundary:
    sample: int
    # 起点不带音频，终点附带本段的完整 PCM。
    pcm: bytes | None = None


class SpeechBuffer:
    def __init__(self, feed, rate: int):
        self.feed = feed
        self.rate = rate
        self.position = self.base = 0
        self.start = None
        self.pcm = bytearray()

    async def append(self, pcm: bytes):
        # 每次 IPC 至多 100 毫秒，限制单次检测开销和未确认的音频量。
        step = self.rate // 5
        for offset in range(0, len(pcm), step):
            chunk = pcm[offset:offset + step]
            self.pcm.extend(chunk)
            self.position += len(chunk) // 2
            for event in self._boundaries(await self.feed(chunk, self.rate)):
                yield event

    async def finish(self):
        return list(self._boundaries(await self.feed(b"", self.rate, True)))

    def _close(self, end):
        pcm = bytes(self.pcm[(self.start - self.base) * 2:(end - self.base) * 2])
        self.start = None
        return Boundary(end, pcm)

    def _boundaries(self, events):
        limit = MAX_SECONDS * self.rate
        for start, end, watermark in events:
            if start >= 0:
                self.start = round(start * self.rate)
                yield Boundary(self.start)
            confirmed = round(watermark * self.rate)
            stop = round(end * self.rate) if end >= 0 else confirmed
            while self.start is not None and stop > self.start + limit:
                cut = self.start + limit
                yield self._close(cut)
                self.start = cut
                yield Boundary(cut)
            if end >= 0 and self.start is not None:
                yield self._close(stop)
            discard = confirmed if self.start is None else min(confirmed, self.start)
            if discard > self.base:
                del self.pcm[:(discard - self.base) * 2]
                self.base = discard
