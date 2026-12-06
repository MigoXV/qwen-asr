"""FireRedVAD 流式前端和 FP32 eager 批推理，源自 fireredvad be066d2。"""
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import json

import numpy as np
import torch

from .audio_feat import AudioFeat
from .audio_stream import AudioStreamResampler
from .constants import FRAME_PER_SECONDS
from .modeling_firered_vad_stream import FireRedVadStreamModel
from .stream_vad_postprocessor import StreamVadPostprocessor

@dataclass
class _StreamState:
    postprocessor: StreamVadPostprocessor
    model_caches: object = None
    audio_buffer: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int16)
    )
    stream_fbank: object = None
    stream_started: bool = False
    resampler: AudioStreamResampler = field(default_factory=AudioStreamResampler)
    input_samples: int = 0
    processed_time: float = 0.0


@dataclass
class PreparedStreamRequest:
    features: list[torch.Tensor]
    input_duration: float
    is_final: bool


class FireRedDetector:
    batch_wait_ms = 5
    chunk_length = 1840  # 25 ms 首帧 + 9 个 10 ms 帧移
    chunk_shift = 1600

    def __init__(self, model_path, device):
        path = Path(model_path)
        for filename in ("config.json", "model.safetensors", "cmvn.ark"):
            if not (path / filename).is_file():
                raise ValueError(f"Missing VAD model file: {path / filename}")
        if json.loads((path / "config.json").read_text())["model_type"] != "firered-vad-stream":
            raise ValueError("Expected firered-vad-stream model")
        self.device = torch.device(device)
        torch.set_num_threads(4)
        model, info = FireRedVadStreamModel.from_pretrained(
            path, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
            raise ValueError(f"Incompatible VAD weights: {info}")
        self.model = model.eval().to(self.device, dtype=torch.float32)
        self.audio_feat = AudioFeat(str(path / "cmvn.ark"))
        self.process_batch([(self.new_stream(), bytes(6400), 16000, True)])

    def new_stream(self):
        return _StreamState(postprocessor=StreamVadPostprocessor(5, .5, 5, 8, 2000, 20),
                            stream_fbank=self.audio_feat.new_stream())

    @torch.inference_mode()
    def process_batch(self, chunks):
        prepared = [self.prepare_stream_request(s, np.frombuffer(pcm, "<i2"), rate, final)
                    for s, pcm, rate, final in chunks]
        events = [[] for _ in chunks]
        for step in range(max(len(p.features) for p in prepared)):
            groups = defaultdict(list)
            for i, request in enumerate(prepared):
                if step < len(request.features):
                    caches = chunks[i][0].model_caches
                    profile = tuple(c.shape[1:] for c in caches) if caches else ()
                    groups[(request.features[step].shape, profile)].append(i)
            for indices in groups.values():
                inputs = torch.stack([prepared[i].features[step] for i in indices]).to(self.device)
                caches = [chunks[i][0].model_caches for i in indices]
                batched = [torch.cat(layer) for layer in zip(*caches, strict=True)] if caches[0] else None
                probs, updated = self.model(inputs, caches=batched, return_dict=False)
                for row, (i, prob) in enumerate(zip(indices, probs.cpu(), strict=True)):
                    state = chunks[i][0]
                    new_cache = [c[row:row + 1] for c in updated]
                    events[i].extend(self.apply_stream_probabilities(state, prob, new_cache))
        for i, request in enumerate(prepared):
            events[i].extend(self.finish_stream_request(chunks[i][0], request))
        return events

    def prepare_stream_request(
        self,
        state: _StreamState,
        audio_chunk: np.ndarray,
        sample_rate: int,
        is_final: bool,
    ) -> PreparedStreamRequest:
        effective_sample_rate = self._accept_stream_audio(
            state, audio_chunk, sample_rate, is_final
        )

        features = []
        while state.audio_buffer.size >= (
            self.chunk_shift if state.stream_started else self.chunk_length
        ):
            consume = self.chunk_shift if state.stream_started else self.chunk_length
            features.append(
                self._prepare_stream_features(
                    state,
                    state.audio_buffer[:consume],
                    effective_sample_rate,
                )
            )
            state.audio_buffer = state.audio_buffer[consume:]
            state.stream_started = True

        if is_final:
            feats = self._prepare_stream_features(
                state,
                state.audio_buffer,
                effective_sample_rate,
                is_final=True,
            )
            if feats.size(0) > 0:
                features.append(feats)
            state.audio_buffer = np.empty(0, dtype=np.int16)

        return PreparedStreamRequest(
            features=features,
            input_duration=self._input_duration(state),
            is_final=is_final,
        )

    def _accept_stream_audio(
        self,
        state: _StreamState,
        audio_chunk: np.ndarray,
        sample_rate: int,
        is_final: bool,
    ) -> int:
        audio_chunk = np.asarray(audio_chunk)
        resampled, effective_sample_rate = state.resampler.process(
            audio_chunk, sample_rate, is_final
        )
        state.input_samples += audio_chunk.size
        if resampled.size:
            state.audio_buffer = np.concatenate((state.audio_buffer, resampled))
        return effective_sample_rate

    @staticmethod
    def _input_duration(state: _StreamState) -> float:
        sample_rate = state.resampler.source_sample_rate
        if sample_rate is None:
            return 0.0
        # 原始样本数决定 EOF；重采样长度舍入不能延长最终水位。
        return (state.input_samples * 1_000_000_000 // sample_rate) / 1_000_000_000

    def apply_stream_probabilities(
        self,
        state: _StreamState,
        probs: torch.Tensor,
        new_caches,
        *,
        commit_model_cache: bool = True,
    ) -> list[tuple[float, float, float]]:
        if commit_model_cache:
            state.model_caches = new_caches
        raw_probs = probs.squeeze().tolist()
        if isinstance(raw_probs, float):
            raw_probs = [raw_probs]
        frame_results = [
            state.postprocessor.process_one_frame(float(raw_prob))
            for raw_prob in raw_probs
        ]
        return list(self._frame_results_to_events(frame_results, state.processed_time))

    def finish_stream_request(
        self,
        state: _StreamState,
        prepared: PreparedStreamRequest,
    ) -> list[tuple[float, float, float]]:
        events = []
        if prepared.is_final:
            if state.postprocessor.last_speech_start_frame >= 0:
                events.append(
                    (
                        -1.0,
                        prepared.input_duration,
                        state.processed_time,
                    )
                )
            state.audio_buffer = np.empty(0, dtype=np.int16)
            state.model_caches = None
            state.stream_fbank.reset()
            state.stream_started = False
            confirmed = prepared.input_duration
        else:
            confirmed = min(
                state.postprocessor.confirmed_frame_count() / FRAME_PER_SECONDS,
                prepared.input_duration,
            )
        if confirmed < state.processed_time:
            raise RuntimeError("VAD confirmation watermark moved backwards")
        if confirmed > state.processed_time or prepared.is_final:
            state.processed_time = confirmed
            events.append((-1.0, -1.0, confirmed))
        return events

    def _prepare_stream_features(
        self,
        state: _StreamState,
        audio_chunk: np.ndarray,
        sample_rate: int,
        is_final: bool = False,
    ) -> torch.Tensor:
        fbank = state.stream_fbank((sample_rate, audio_chunk), is_final=is_final)
        if self.audio_feat.cmvn is not None:
            fbank = self.audio_feat.cmvn(fbank)
        return torch.from_numpy(fbank).float()

    def _frame_results_to_events(
        self,
        frame_results,
        processed_time: float,
    ):
        for frame_result in frame_results:
            if frame_result.is_speech_start:
                yield (
                    self._frame_to_seconds(frame_result.speech_start_frame),
                    -1.0,
                    processed_time,
                )
            if frame_result.is_speech_end:
                yield (
                    -1.0,
                    self._frame_to_seconds(frame_result.speech_end_frame),
                    processed_time,
                )

    @staticmethod
    def _frame_to_seconds(frame_idx: int) -> float:
        return max(0, frame_idx - 1) / FRAME_PER_SECONDS
