"""PCM16 双阈值端点检测。每条流独占其帧缓冲和时间轴。"""
from dataclasses import dataclass

import numpy as np


@dataclass
class EnergyStream:
    tail: bytes = b""
    position: int = 0
    loud: int = 0
    quiet: int = 0
    start: int | None = None
    last_end: int = 0

    def feed(self, pcm: bytes, rate: int, final: bool):
        data = self.tail + pcm
        frame = rate // 50
        size = frame * 2
        used = len(data) if final else len(data) // size * size
        self.tail = data[used:]
        events = []
        for offset in range(0, used, size):
            samples = np.frombuffer(data[offset:min(offset + size, used)], "<i2").astype(np.float32)
            power = np.mean(samples * samples) / (32768.0 ** 2)
            self.position += len(samples)
            if self.start is None:
                self.loud = self.loud + len(samples) if power >= 10 ** -3.5 else 0
                if self.loud >= 3 * frame:
                    self.start = max(self.last_end, self.position - self.loud - 10 * frame)
                    events.append((self.start / rate, -1, self.start / rate))
                    self.quiet = 0
            else:
                self.quiet = self.quiet + len(samples) if power < 10 ** -4.5 else 0
                if self.quiet >= 15 * frame:
                    self.last_end = self.position - self.quiet
                    events.append((-1, self.last_end / rate, self.last_end / rate))
                    self.start = None
                    self.loud = 0
        if final and self.start is not None:
            events.append((-1, self.position / rate, self.position / rate))
            self.start = None
        # 未知的未来起点可能因 pre-roll 而向前回溯。
        confirmed = max(self.last_end, self.position - self.loud - 10 * frame)
        if self.start is not None:
            confirmed = self.position - self.quiet
        if final:
            confirmed = self.position
        events.append((-1, -1, confirmed / rate))
        return events


class EnergyDetector:
    batch_wait_ms = 0

    def new_stream(self):
        return EnergyStream()

    def process_batch(self, chunks):
        return [state.feed(audio, rate, final) for state, audio, rate, final in chunks]
