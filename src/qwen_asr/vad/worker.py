"""有界 IPC；同一会话一次只执行一个块，不同流一起执行。"""
from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import time
import uuid

import zmq

from .energy import EnergyDetector
from .config import VadKind
from .protocol import (EngineError, FailedPreconditionError, InvalidArgumentError,
                       Operation, ResourceExhaustedError, Status, build_response,
                       pack_metadata, unpack_metadata, validate_request)


@dataclass
class Stream:
    detector: VadKind
    state: object
    sequence: int = 0
    rate: int = 0


def run_worker(endpoint, parent_pid, model, device, limits, errors):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        detectors = {VadKind.ENERGY: EnergyDetector()}
        if model is not None:
            from .firered import FireRedDetector
            detectors[VadKind.FIRERED] = FireRedDetector(model, device)
        with zmq.Context() as context, context.socket(zmq.ROUTER) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.RCVHWM, limits.ingress_capacity)
            socket.setsockopt(zmq.SNDHWM, limits.ingress_capacity)
            socket.bind(endpoint)
            serve_worker(socket, parent_pid, detectors, limits)
    except BaseException as exc:
        errors.send(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        errors.close()
        # SIGKILL 会跳过父进程的 TemporaryDirectory 清理。
        if os.getppid() != parent_pid:
            socket_path = Path(endpoint.removeprefix("ipc://"))
            socket_path.unlink(missing_ok=True)
            if socket_path.parent.exists():
                socket_path.parent.rmdir()


def serve_worker(socket, parent_pid, detectors, limits):
    generation = uuid.uuid4().hex
    streams = {}
    histogram = {}

    def reply(identity, request, **fields):
        metadata = build_response(request["request_id"], generation, **fields)
        socket.send_multipart([identity, pack_metadata(metadata), b""])

    while os.getppid() == parent_pid:
        if not socket.poll(100):
            continue
        batches = defaultdict(list)
        queued = set()
        firered_deadline = 0.
        while len(queued) < limits.max_batch_size:
            identity, header, audio = socket.recv_multipart()
            request = unpack_metadata(header)
            try:
                op = validate_request(request, audio, 4 * 1024 * 1024)
                sid = request["session_id"]
                if op == Operation.HEALTH:
                    reply(identity, request, sessions=len(streams), batches=histogram,
                          detectors=[kind.value for kind in detectors])
                elif op == Operation.SHUTDOWN:
                    reply(identity, request)
                    return
                elif request["generation"] != generation:
                    raise FailedPreconditionError("stale VAD worker generation")
                elif op == Operation.CANCEL:
                    # 客户端随后关闭整条流。已提交计算的结果由请求 ID 隔离。
                    pass
                elif op == Operation.STREAM_CLOSE:
                    streams.pop(sid, None)
                    reply(identity, request)
                elif time.monotonic_ns() >= request["deadline_ns"]:
                    reply(identity, request, status=Status.DEADLINE_EXCEEDED, message="VAD queue deadline exceeded")
                elif op == Operation.STREAM_OPEN:
                    if sid in streams:
                        raise FailedPreconditionError("VAD session already open")
                    if len(streams) >= limits.max_sessions:
                        raise ResourceExhaustedError("VAD session capacity reached")
                    try:
                        kind = VadKind(request.get("detector"))
                        detector = detectors[kind]
                    except (ValueError, KeyError) as exc:
                        raise InvalidArgumentError("VAD detector is unavailable") from exc
                    streams[sid] = Stream(kind, detector.new_stream())
                    reply(identity, request)
                elif op == Operation.STREAM_CHUNK:
                    stream = streams.get(sid)
                    rate = request["sample_rate"]
                    if stream is None or stream.sequence + 1 != request["sequence"]:
                        raise FailedPreconditionError("unknown or out-of-order VAD stream")
                    if rate not in (16000, 24000) or stream.rate not in (0, rate) or len(audio) % 2:
                        raise InvalidArgumentError("invalid PCM format")
                    if sid in queued:
                        raise FailedPreconditionError("previous VAD chunk still pending")
                    stream.sequence += 1
                    stream.rate = rate
                    kind = stream.detector
                    queued.add(sid)
                    batches[kind].append((identity, request, (stream.state, audio, rate, request["is_final"])))
                    if kind == VadKind.FIRERED and not firered_deadline:
                        firered_deadline = time.monotonic() + detectors[kind].batch_wait_ms / 1000
                else:
                    raise InvalidArgumentError("unsupported VAD operation")
            except EngineError as exc:
                reply(identity, request, status=exc.status, message=str(exc))
            wait = 0
            if firered_deadline and any(s.detector == VadKind.FIRERED and sid not in queued
                                        for sid, s in streams.items()):
                wait = max(0, int((firered_deadline - time.monotonic()) * 1000))
            if not socket.poll(wait):
                break
        # 有同批请求时，先返回能量检测，再执行 FireRed。
        for kind in detectors:
            batch = batches.get(kind)
            if not batch:
                continue
            # 模型故障使进程退出，避免在半更新的缓存上继续推理。
            outputs = detectors[kind].process_batch([entry[2] for entry in batch])
            histogram[str(len(batch))] = histogram.get(str(len(batch)), 0) + 1
            for (identity, request, _), events in zip(batch, outputs, strict=True):
                reply(identity, request, events=events)
