"""用命名软提示转写一段 WAV，打印 Realtime 终稿。"""

from argparse import ArgumentParser
from base64 import b64encode
from os import getenv
from pathlib import Path
import wave

from openai import OpenAI

parser = ArgumentParser(description=__doc__)
parser.add_argument("audio", type=Path, help="最长 20 秒的 16 或 24 kHz 单声道 PCM16 WAV")
parser.add_argument("--model", default="qwen3-asr")
parser.add_argument("--soft-prompt", default="names", help="服务端加载的张量名")
parser.add_argument("--hotwords", help="随软提示附加的文本热词")
args = parser.parse_args()

with wave.open(str(args.audio), "rb") as audio:
    rate = audio.getframerate()
    frames = audio.getnframes()
    if rate not in (16000, 24000) or audio.getnchannels() != 1 or audio.getsampwidth() != 2:
        parser.error("需要 16 或 24 kHz 单声道 PCM16 WAV")
    if not 0 < frames <= 20 * rate:
        parser.error("录音须大于 0 秒且最长 20 秒")
    pcm = audio.readframes(frames)
    if len(pcm) != frames * 2:
        parser.error("WAV 数据不完整")

prompt = f"<soft-prompt {args.soft_prompt}>"
if args.hotwords:
    prompt += "\n" + args.hotwords

with OpenAI(
    base_url=getenv("OPENAI_BASE_URL") or "http://127.0.0.1:50052/v1",
    api_key=getenv("OPENAI_API_KEY") or "local",
    max_retries=0,
) as client, client.realtime.connect(extra_query={"intent": "transcription"}) as connection:
    created = connection.recv()
    if created.type != "session.created":
        raise RuntimeError(f"无法建立转写会话 {created}")
    connection.session.update(session={"type": "transcription", "audio": {"input": {
        "format": {"type": "audio/pcm", "rate": rate},
        "transcription": {"model": args.model, "prompt": prompt},
        "turn_detection": None,
    }}})
    updated = connection.recv()
    if updated.type != "session.updated":
        raise RuntimeError(f"转写会话配置失败 {updated}")
    connection.input_audio_buffer.append(audio=b64encode(pcm).decode("ascii"))
    connection.input_audio_buffer.commit()
    for event in connection:
        if event.type == "conversation.item.input_audio_transcription.completed":
            print(event.transcript)
            break
        if event.type in ("error", "conversation.item.input_audio_transcription.failed"):
            raise RuntimeError(event.error.message)
    else:
        raise RuntimeError("连接在收到终稿前关闭")
