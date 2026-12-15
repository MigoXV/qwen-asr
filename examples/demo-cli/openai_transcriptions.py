"""上传一段录音并打印转写。"""

from argparse import ArgumentParser
from os import getenv
from pathlib import Path

from openai import OpenAI

parser = ArgumentParser(description=__doc__)
parser.add_argument("audio", type=Path, help="录音文件路径")
parser.add_argument("--model", default="qwen3-asr")
args = parser.parse_args()

with OpenAI(
    base_url=getenv("OPENAI_BASE_URL") or "http://127.0.0.1:50052/v1",
    api_key=getenv("OPENAI_API_KEY") or "local",
    max_retries=0,
) as client, args.audio.open("rb") as audio:
    result = client.audio.transcriptions.create(model=args.model, file=audio)
    print(result.text)
