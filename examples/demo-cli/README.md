# OpenAI SDK 最小验证示例

启动 Qwen-ASR 服务后，在仓库根目录用已安装 `openai` 的 Poetry 环境运行。将示例中的录音路径替换为你的 WAV 文件。

```bash
poetry run python examples/demo-cli/openai_models.py
poetry run python examples/demo-cli/openai_transcriptions.py data-bin/2026-10-14/rita.wav
poetry run python examples/demo-cli/openai_chat_completions.py data-bin/2026-10-14/rita.wav
poetry run python examples/demo-cli/openai_responses.py data-bin/2026-10-14/rita.wav
poetry run python examples/demo-cli/openai_realtime.py data-bin/2026-10-14/rita.wav
```

默认连接 `http://127.0.0.1:50052/v1`。使用其他实例时设置 `OPENAI_BASE_URL`，地址需包含 `/v1`。若网关要求鉴权，设置 `OPENAI_API_KEY`。转写脚本默认为 `qwen3-asr`，可用 `--model` 指定模型列表里的其他名称。

模型列表每行输出一个模型 ID。转写脚本直接打印原文，失败时保留错误信息和非零退出码。

Realtime 脚本手动提交一段 20 秒以内的 16 或 24 kHz 单声道 PCM16 WAV，默认在 `prompt` 首行发送 `<soft-prompt names>`。用 `--soft-prompt` 选择服务端已加载的其他张量，用 `--hotwords "张三 李四"` 附加文本热词。服务端启动配置见[命名软提示](../../docs/operations.md#命名软提示)。使用本地 TLS 证书时，将 `OPENAI_BASE_URL` 设为 HTTPS 地址，并用 `SSL_CERT_FILE` 指定 PEM 格式的 CA 证书。

## AHA 说话人事件

在支持 dummy 向量检索的 Audio Harness 实例上，从已发布的 `ai-meeting` 创建测试路由。将 `--asr-target` 指向 Harness 可以访问的 Qwen-ASR gRPC 地址。示例使用与 Qwen-ASR 同机的 Harness 和它的本地 TLS 证书。

```bash
AHA_TEST_URL=https://127.0.0.1:54802
AHA_TEST_CA=/workspace/sidecars/audio-harness/model-bin/realtime-tls/cert.pem
poetry run python examples/demo-cli/configure_aha_meeting.py \
  --base-url "$AHA_TEST_URL" --ca-file "$AHA_TEST_CA" --asr-target 127.0.0.1:50051
poetry run python examples/demo-cli/aha_speaker_transcription.py data-bin/2026-10-14/rita.wav \
  --base-url "$AHA_TEST_URL" --ca-file "$AHA_TEST_CA" --expect-dummy-vector
```

`ai-meeting-qwen-asr` 保留原工作流的正式和预览分支。说话人分离使用单说话人占位，向量搜索出口返回 `groups: []`。验收脚本用已安装的 `aha-python` 输出 JSON Lines，可用 `--turns 2` 等待至少两个关联完整的说话人终稿。若源工作流没有向量检索出口，省略 `--expect-dummy-vector`。
