# Copyright 2026 Xiaohongshu. (Author: Kaituo Xu, Wenpeng Li, Kai Huang, Kun Liu)

import math
import os

import kaldiio
import kaldi_native_fbank as knf
import numpy as np


class AudioFeat:
    def __init__(self, kaldi_cmvn_file):
        self.cmvn = CMVN(kaldi_cmvn_file) if kaldi_cmvn_file != "" else None
        self.fbank_kwargs = dict(
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0,
        )

    def new_stream(self):
        return KaldifeatFbank(**self.fbank_kwargs)


class CMVN:
    def __init__(self, kaldi_cmvn_file):
        self.dim, self.means, self.inverse_std_variances =             self.read_kaldi_cmvn(kaldi_cmvn_file)

    def __call__(self, x, is_train=False):
        assert x.shape[-1] == self.dim, "CMVN dim mismatch"
        out = x - self.means
        out = out * self.inverse_std_variances
        return out

    def read_kaldi_cmvn(self, kaldi_cmvn_file):
        assert os.path.exists(kaldi_cmvn_file)
        stats = kaldiio.load_mat(kaldi_cmvn_file)
        assert stats.shape[0] == 2
        dim = stats.shape[-1] - 1
        count = stats[0, dim]
        assert count >= 1
        floor = 1e-20
        means = []
        inverse_std_variances = []
        for d in range(dim):
            mean = stats[0, d] / count
            means.append(mean.item())
            variance = (stats[1, d] / count) - mean * mean
            if variance < floor:
                variance = floor
            istd = 1.0 / math.sqrt(variance)
            inverse_std_variances.append(istd)
        return dim, np.array(means), np.array(inverse_std_variances)


class KaldifeatFbank:
    def __init__(self, num_mel_bins=80, frame_length=25, frame_shift=10,
                 dither=0):
        self.dither = dither
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = 16000
        opts.frame_opts.frame_length_ms = frame_length
        opts.frame_opts.frame_shift_ms = frame_shift
        opts.frame_opts.dither = dither
        opts.frame_opts.snip_edges = True
        opts.mel_opts.num_bins = num_mel_bins
        opts.mel_opts.debug_mel = False
        self.opts = opts
        self.reset()

    def reset(self):
        self.online_fbank = knf.OnlineFbank(self.opts)
        self.read_index = 0

    def __call__(self, wav, *, is_final=False):
        rate, samples = wav
        stream = self.online_fbank
        stream.accept_waveform(rate, samples.tolist())
        if is_final:
            stream.input_finished()
        end = stream.num_frames_ready
        if self.read_index == end:
            return np.empty((0, stream.dim), dtype=np.float32)
        frames = np.stack([stream.get_frame(i) for i in range(self.read_index, end)])
        stream.pop(end - self.read_index)
        self.read_index = end
        return frames
