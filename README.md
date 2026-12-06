# Qwen3-ASR gRPC 服务

通过 vLLM 异步接口提供语音识别，支持 CPU、CUDA、Ascend 910B 和 Ascend 310P。
gRPC 异步接收请求，ASR 使用有界线程池做预处理，由 vLLM 调度模型。连续转写使用独立 VAD Worker 检测语音边界。

## 安装

使用 Python `>=3.10,<3.13` 和 Poetry。先按[运行环境说明](docs/operations.md#运行环境)准备对应硬件的运行栈，再安装应用：

```bash
poetry install
```

已有完整运行环境、只更新当前应用及插件入口元数据时，执行 `poetry install --only-root`。
公共锁文件维护应用依赖，互斥的 Torch、vLLM 与设备运行栈由部署材料维护。

## 启动与检查

```bash
poetry run python -m qwen_asr.commands.app serve \
  --backend cuda --model /path/to/Qwen3-ASR-0.6B --port 50051

poetry run python -m qwen_asr.commands.app serve --help
```

`--backend` 可选 `cpu`、`cuda`、`ascend-910b`、`ascend-310p`，与实际设备不匹配时启动失败。
完整参数及环境变量通过 `serve --help` 查看；平台默认值由 Backend 配置维护。
服务完成模型和前端链路预热后才开放端口。就绪检查、平台启动入口和故障排查见[运维说明](docs/operations.md)。

`StreamingRecognize` 接收一条配置和一条完整音频，再返回增量转写。输入为单声道 PCM16 或 PCM16 WAV，最长 30 秒；该接口用于整段音频识别。

### 连续转写

同一明文 gRPC 端口同时提供 `aha.grpc.v1.AhaRealtime/Connect`。默认管线 `qwen3-asr-energy` 使用 CPU 能量双阈值 VAD。要额外启用 `qwen3-asr-firered`，传入含有 `config.json`、`model.safetensors` 和 `cmvn.ark` 的本地流式模型目录。

```bash
poetry run qwen-asr serve --backend cuda --model /models/Qwen3-ASR \
  --vad-model-path /models/firered-vad-stream --vad-device cuda:0 --http-port 50052

curl -fsS http://127.0.0.1:50052/v1/models
```

`--vad-device` 默认 `cpu`，独立于 ASR 后端。HTTP 端口默认取 gRPC 端口加一，也可用 `QWEN_ASR_HTTP_PORT` 配置。

客户端以 metadata `intent=transcription` 连接，在首次 `session.update` 的 `audio.input.transcription.model` 中选择列表里的模型名。省略该字段时使用 `qwen3-asr-energy`。旧客户端若发送 `default-audio`，请改用新名称。收到 `session.updated` 后可持续追加 16 或 24 kHz 单声道 PCM16LE 原始字节。断句后收到正式文本增量和最终结果。[连续转写协议与验证](docs/operations.md#aha-grpc-连续转写)

## 项目说明

- [架构与责任边界](docs/architecture.md)：`backends` 与 `engines` 的区别、调用链和扩展位置。
- [运维与验证](docs/operations.md)：部署材料、启动关闭、检查入口及已验证范围。

## 开发

先阅读 [AGENTS.md](AGENTS.md)。[项目技能](AGENTS.md#项目技能)按任务覆盖公共链路、平台后端、实机验证和文档维护，也可在请求中用 `$qwen-asr-change` 等名称显式调用。
测试命令、环境条件及实验产物位置见[验证入口](docs/operations.md#验证入口)，按改动选择验证范围。

## 历史记录

旧命令及内部路径已在架构重构中移除，现有环境升级后需刷新包的入口元数据。
历史实验报告和原始数据保存在 Git 历史中，查阅方法见[验证记录](docs/operations.md#验证记录)。
