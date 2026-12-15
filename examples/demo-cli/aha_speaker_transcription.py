"""通过 Audio Harness 回放 WAV，检查 AHA 说话人转写事件。"""

import argparse
import asyncio
import ssl
import wave

from aha import AsyncAudioHarness, AudioFormat

SPEAKER = "x_aha.input_audio_transcription.speaker."
STANDARD = "conversation.item.input_audio_transcription."


async def replay(args):
    with wave.open(args.audio, "rb") as source:
        rate = source.getframerate()
        if rate not in (16000, 24000) or source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("需要 16 或 24 kHz 单声道 PCM16 WAV")
        pcm = source.readframes(source.getnframes())

    tls = ssl.create_default_context(cafile=args.ca_file) if args.ca_file else None
    async with AsyncAudioHarness(base_url=args.base_url, ssl_context=tls) as client:
        async with client.transcriptions.connect(model=args.model, audio=AudioFormat.pcm16(rate)) as session:
            async def send():
                await session.send_audio(pcm)
                await session.input_audio_buffer.commit()

            async def receive():
                local, items, speakers = {}, {}, {}
                vectors = 0
                async for event in session.events():
                    print(event.model_dump_json(exclude_none=True), flush=True)
                    if event.type == "error" and event.error.code not in {"input_audio_buffer_commit_empty"}:
                        raise RuntimeError(event.error.message)
                    if event.type in {SPEAKER + "failed", STANDARD + "failed", "x_aha.diarization.local.failed"}:
                        raise RuntimeError(event.error.message)
                    if event.type == "x_aha.diarization.local.completed":
                        local.update((s.segment_id, event.batch_id) for s in event.segments)
                    elif event.type == STANDARD + "completed":
                        items[event.item_id] = event.transcript
                    elif event.type == SPEAKER + "completed":
                        speakers[event.segment_id] = event
                    elif args.expect_dummy_vector and event.type == "x_aha.vector.search.completed":
                        if event.groups or event.embedding is not None:
                            raise RuntimeError("占位向量检索应返回空候选")
                        vectors += 1
                    elif args.expect_dummy_vector and event.type == "x_aha.vector.search.failed":
                        raise RuntimeError(event.error.message)
                    has_vectors = not args.expect_dummy_vector or vectors >= args.turns
                    if has_vectors and len({e.item_id for e in speakers.values()}) >= args.turns and all(
                        local.get(e.segment_id) == e.batch_id and items.get(e.item_id) and e.transcript.strip()
                        for e in speakers.values()
                    ):
                        return
                raise RuntimeError("会话在收到关联完整的说话人终稿前关闭")

            sender = asyncio.create_task(send())
            receiver = asyncio.create_task(receive())
            try:
                await asyncio.gather(sender, receiver)
            finally:
                for task in (sender, receiver):
                    task.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--ca-file")
    parser.add_argument("--model", default="ai-meeting-qwen-asr")
    parser.add_argument("--turns", type=int, default=1, help="至少等待的说话人条目数")
    parser.add_argument("--expect-dummy-vector", action="store_true", help="同时检查空候选向量检索事件")
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    if args.turns < 1:
        parser.error("--turns 必须大于 0")
    asyncio.run(asyncio.wait_for(replay(args), timeout=args.timeout))


if __name__ == "__main__":
    main()
