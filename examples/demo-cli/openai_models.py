"""列出服务实例提供的转写模型。"""

from os import getenv

from openai import OpenAI

with OpenAI(
    base_url=getenv("OPENAI_BASE_URL") or "http://127.0.0.1:50052/v1",
    api_key=getenv("OPENAI_API_KEY") or "local",
    max_retries=0,
) as client:
    for model in client.models.list().data:
        print(model.id)
