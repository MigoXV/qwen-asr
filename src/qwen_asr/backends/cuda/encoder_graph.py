"""有界编码器执行图；每个图的输入、长度与输出由所属 Worker 持有。"""

from collections import OrderedDict
from dataclasses import dataclass
import logging
import threading

import torch

logger = logging.getLogger(__name__)


@dataclass
class _Entry:
    graph: torch.cuda.CUDAGraph
    hidden: torch.Tensor
    lengths: torch.Tensor
    maximum: torch.Tensor
    output: torch.Tensor


class EncoderGraphCache:
    max_entries = 4
    max_history = 64
    max_tokens = 1536

    def __init__(self, forward):
        self.forward = forward
        self.entries = OrderedDict()
        self.seen = OrderedDict()
        self.owner = threading.get_ident()
        self.stats = dict(captures=0, replays=0, eager=0, evictions=0)

    def __call__(self, hidden, lengths, maximum):
        if threading.get_ident() != self.owner:
            raise RuntimeError('Encoder graph must run on its owning Worker thread')
        if (hidden.device.type != 'cuda' or hidden.dtype != torch.bfloat16
                or hidden.ndim != 2 or hidden.shape[1] != 1024
                or not 0 < hidden.shape[0] <= self.max_tokens
                or lengths.device != hidden.device or lengths.dtype != torch.int32
                or lengths.ndim != 1 or maximum is None or maximum.device.type != 'cpu'
                or torch.is_grad_enabled()):
            self.stats['eager'] += 1
            return self.forward(hidden, lengths, maximum)
        if torch.cuda.is_current_stream_capturing():
            self.stats['eager'] += 1
            return self.forward(hidden, lengths, maximum)
        key = (tuple(hidden.shape), hidden.device, tuple(lengths.shape), maximum.item())
        hits = self.seen.get(key, 0) + 1
        self.seen[key] = hits
        self.seen.move_to_end(key)
        if len(self.seen) > self.max_history:
            self.seen.popitem(last=False)
        # 不为偶发输入分配图资源；前两次 eager 也完成该形状的 kernel 预热。
        if hits < 3:
            self.stats['eager'] += 1
            return self.forward(hidden, lengths, maximum)
        if key not in self.entries:
            if len(self.entries) == self.max_entries:
                torch.cuda.synchronize(hidden.device)
                _, old = self.entries.popitem(last=False)
                old.graph.reset()
                del old
                self.stats['evictions'] += 1
            captured_hidden = hidden.contiguous().clone()
            captured_lengths = lengths.clone()
            captured_maximum = maximum.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self.forward(captured_hidden, captured_lengths, captured_maximum)
            self.entries[key] = _Entry(graph, captured_hidden, captured_lengths,
                                       captured_maximum, output)
            self.stats['captures'] += 1
            logger.info('CUDA encoder graph captured: tokens=%d windows=%d profiles=%d/%d',
                        hidden.shape[0], lengths.numel()-1, len(self.entries), self.max_entries)
        entry = self.entries[key]
        self.entries.move_to_end(key)
        # FlashAttention 读取长度数组的值；相同形状/最大窗口可更新不同分区。
        entry.hidden.copy_(hidden)
        entry.lengths.copy_(lengths)
        entry.graph.replay()
        self.stats['replays'] += 1
        # vLLM 多模态缓存可能持有返回值，不能暴露下一次 replay 会覆盖的存储。
        return entry.output.clone()
