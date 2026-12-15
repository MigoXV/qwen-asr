"""通过 Chat Completions 转写一段 WAV。"""

from argparse import ArgumentParser
from base64 import b64encode
from os import getenv
from pathlib import Path

from openai import OpenAI

parser = ArgumentParser(description=__doc__)
parser.add_argument("audio", type=Path, help="WAV 文件路径")
parser.add_argument("--model", default="qwen3-asr")
args = parser.parse_args()
encoded = b64encode(args.audio.read_bytes()).decode("ascii")

with OpenAI(
    base_url=getenv("OPENAI_BASE_URL") or "http://127.0.0.1:50052/v1",
    api_key=getenv("OPENAI_API_KEY") or "local",
    max_retries=0,
) as client:
    result = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}},
        ]}],
    )
    print(result.choices[0].message.content)
