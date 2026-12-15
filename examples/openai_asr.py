"""用一条短 WAV 录音调用五个 OpenAI 兼容入口，可选 AHA 扩展。"""

import argparse
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import wave

from openai import OpenAI


def read_transcript(events):
    for event in events:
        if event.type == "conversation.item.input_audio_transcription.completed":
            return event.transcript
        if event.type in ("error", "conversation.item.input_audio_transcription.failed"):
            raise RuntimeError(event.error.message)
    raise RuntimeError("连接在收到终稿前关闭")


def realtime(client, model, pcm, rate):
    with client.realtime.connect(extra_query={"intent": "transcription"}) as connection:
        if connection.recv().type != "session.created":
            raise RuntimeError("无法创建转写会话")
        connection.session.update(session={"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": rate},
            "transcription": {"model": model},
            "turn_detection": None,
        }}})
        event = connection.recv()
        if event.type != "session.updated":
            raise RuntimeError(str(event))
        connection.input_audio_buffer.append(audio=b64encode(pcm).decode())
        connection.input_audio_buffer.commit()
        return read_transcript(connection)


def aha_realtime(base_url, model, pcm, rate):
    from aha import AudioFormat, AudioHarness

    with AudioHarness(base_url=base_url) as client:
        with client.transcriptions.connect(
            model=model, audio=AudioFormat.pcm16(rate),
            session={"audio": {"input": {"turn_detection": None}}},
        ) as session:
            session.send_audio(pcm)
            session.input_audio_buffer.commit()
            return read_transcript(session.events())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="最长 20 秒的 16 或 24 kHz 单声道 PCM16 WAV")
    parser.add_argument("--base-url", default="http://127.0.0.1:50052/v1")
    parser.add_argument("--model", default="qwen3-asr")
    parser.add_argument("--aha", action="store_true", help="额外通过 aha-python 转写一次")
    args = parser.parse_args()
    data = args.wav.read_bytes()
    with wave.open(BytesIO(data), "rb") as audio:
        rate = audio.getframerate()
        if (audio.getnchannels() != 1 or audio.getsampwidth() != 2 or rate not in (16000, 24000)
                or not 0 < audio.getnframes() <= 20 * rate):
            parser.error("请选择 20 秒以内的 16 或 24 kHz 单声道 PCM16 WAV")
        pcm = audio.readframes(audio.getnframes())
    model = args.model
    encoded = b64encode(data).decode()
    with OpenAI(base_url=args.base_url, api_key="local", max_retries=0) as client:
        print("Models", [entry.id for entry in client.models.list().data])
        result = client.audio.transcriptions.create(model=model, file=(args.wav.name, data))
        print("Transcription", result.text)

        reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}},
        ]}])
        print("Chat", reply.choices[0].message.content)

        with client.responses.stream(model=model, store=False, input=[{"role": "user", "content": [
            {"type": "input_audio", "audio_url": "data:audio/wav;base64," + encoded},
        ]}]) as stream:
            print("Responses", end=" ", flush=True)
            for event in stream:
                if event.type == "response.output_text.delta":
                    print(event.delta, end="", flush=True)
                elif event.type == "response.failed":
                    raise RuntimeError(event.response.error.message)
            print()
            print("Responses 终稿", stream.get_final_response().output_text)
        print("Realtime", realtime(client, model, pcm, rate))
    if args.aha:
        print("AHA", aha_realtime(args.base_url, model, pcm, rate))


if __name__ == "__main__":
    main()
