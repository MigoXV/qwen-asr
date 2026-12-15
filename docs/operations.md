# 运维与验证

## 运行环境

从仓库根目录操作，Python 命令使用 `poetry run`。
先准备目标平台运行栈，再执行 `poetry install`；已有完整环境只更新应用及 vLLM 插件元数据时使用 `poetry install --only-root`。
公共 `poetry.lock` 维护应用依赖，不统一管理互斥的 Torch、vLLM、CUDA/NPU 组合。

| 平台 | 运行栈与构建材料的权威来源 | 启动入口 |
| --- | --- | --- |
| CPU | [Dockerfile](../docker/cpu-amd64.dockerfile) 的基础镜像 | 公共 `serve --backend cpu` |
| CUDA | [CU128 Dockerfile](../docker/cu128.dockerfile)、[CU130 Dockerfile](../docker/cu130.dockerfile) 的基础镜像 | 公共 `serve --backend cuda` |
| Ascend 910B | [约束](../deploy/ascend_910b/constraints.txt)、[补丁](../deploy/ascend_910b/patches/)、[安装脚本](../scripts/install_ascend.sh)中的源码 revision 和构建步骤 | [serve_ascend.sh](../scripts/serve_ascend.sh) |
| Ascend 310P | [约束](../deploy/ascend_310p/constraints.txt)、[源码校验](../deploy/ascend_310p/sources.sha256)、[Dockerfile](../docker/ascend310p.dockerfile) | [serve_ascend310p.sh](../scripts/serve_ascend310p.sh) |

版本与平台默认值在上述材料及 Backend 中维护，文档不另建版本或参数镜像表。
910B 的 CANN、算子包和 NNAL 前置条件见安装脚本；运行根目录由 [env_ascend_291.sh](../scripts/env_ascend_291.sh) 的 `QWEN_RUNTIME_ROOT` 配置。
310P 离线源码缓存位于被忽略的 `deploy/ascend310p-source-cache/`，应用更新镜像使用 [ascend310p-app.dockerfile](../docker/ascend310p-app.dockerfile)。

## 启动与关闭

CPU/CUDA 或已准备好 Ascend 环境时，使用公共入口：

```bash
poetry run python -m qwen_asr.commands.app serve \
  --backend cuda --model /path/to/Qwen3-ASR-0.6B --port 50051
poetry run python -m qwen_asr.commands.app serve --help
```

`--backend` 和 `--model` 必填，可分别通过 `QWEN_ASR_BACKEND`、`QWEN_ASR_MODEL` 设置。
完整参数与环境变量见 help，平台默认值由对应 Backend 决定。
CUDA 默认 4 槽并按并发上下文计算 KV 池；A100 40 GiB 的 4/8 槽环境示例及启动方法见 [CUDA 部署说明](../deploy/cuda/README.md)。
使用分配给当前任务的设备和端口，通过 `CUDA_VISIBLE_DEVICES` 或 `ASCEND_RT_VISIBLE_DEVICES` 选择设备；指定后端与实际设备不匹配时启动失败。

910B 在满足安装脚本前置条件并准备环境后启动：

```bash
bash scripts/serve_ascend.sh --model /path/to/Qwen3-ASR-1.7B
```

310P 在 ARM64 宿主机、已构建对应镜像后启动单设备容器，替换为已分配的设备编号和端口：

```bash
MODEL_DIR=/path/to/Qwen3-ASR-0.6B NPU=0 PORT=50011 bash scripts/serve_ascend310p.sh
```

310P 脚本默认前台，`DETACH=1` 可后台运行，`NAME` 可指定容器名。模型外置只读挂载；910B 专属优化由其 Backend 检查，不能直接用于其他平台。
脚本在宿主机发布 `PORT` 和 `HTTP_PORT`，后者默认取 `PORT + 1`。容器内分别监听 50011 和 50012。手动启动 CPU 或 CUDA 容器时可用 `-p 50051:50051 -p 50052:50052` 发布两个默认端口。

日志出现 `ASR ready` 且完整识别请求成功后判定服务就绪。应用在监听前完成模型及前端链路预热。
向当前实例发送 SIGINT/SIGTERM，由 Application 按顺序关闭 HTTP、gRPC、引擎与线程池。容器使用当前实例的容器名执行停止操作。
关闭后检查对应端口、应用及 vLLM 子进程、设备内存和共享内存是否释放。只清理本任务创建的资源。
引擎故障会使应用退出，重启交给外部服务管理器；第三方 CPU 线程永久阻塞时也由外部编排终止整个实例。

## 请求与排查

`StreamingRecognize` 先发送配置，再发送且仅发送一条完整音频，随后结束输入流。
输入为单声道 PCM16 或合法 PCM16 WAV，采样率为正且与 WAV 一致，最长 30 秒，消息上限 4 MiB。
输出是整段音频的增量转写。协议定义见 [ux_speech.proto](../protos/asr/ux_speech.proto)。
协议源文件在根目录的 `protos/`。在包含 `grpcio==1.78.0`、`grpcio-tools==1.78.0` 和 `mypy-protobuf` 的 Poetry 环境中，运行 `bash scripts/run_grpcio_tools.sh`。该脚本将 UxSpeech 和 AHA 的 Python 代码及类型声明分别生成到 `src/qwen_asr/protos/asr/` 和 `src/qwen_asr/protos/aha_grpc/v1/`。升级 AHA 协议时，同步同一上游 revision 的 `codec_schema.json`。

| 现象 | 优先检查 |
| --- | --- |
| 启动失败或参数不受支持 | Backend 与真实设备是否匹配、当前运行栈是否来自对应构建材料、插件元数据是否已刷新；保留原始异常 |
| 长时间未开放端口 | 模型加载、图编译和前端预热日志；预热失败或超时不会开放服务 |
| `INVALID_ARGUMENT` | 配置/音频消息顺序、声道/编码/采样率与音频长度 |
| `RESOURCE_EXHAUSTED` | `max-inflight` 覆盖读取到响应的完整 RPC，含尚未上传音频的请求；取消后的 CPU 任务完成前仍占预处理容量 |
| `DEADLINE_EXCEEDED` | 客户端 deadline 与服务超时取较小值；检查输入准备与生成耗时 |
| 引擎故障或退出后资源未释放 | 应用和 vLLM 日志、当前实例子进程及设备资源；不从 API 侧销毁 Worker 拥有的设备对象 |

## OpenAI 兼容接口

HTTP 和 WebSocket 共用 `--http-port`（`QWEN_ASR_HTTP_PORT`），默认是 gRPC 端口加一。默认监听明文连接。成对设置 `--http-certfile` 和 `--http-keyfile`（环境变量 `QWEN_ASR_HTTP_CERTFILE` 和 `QWEN_ASR_HTTP_KEYFILE`）可启用同端口的 HTTPS 和 WSS。对外服务时由网关处理鉴权，并配置 WebSocket 升级、关闭 SSE 缓冲、按录音大小和处理时间调整上传上限和超时。

用 `curl -fsS http://127.0.0.1:50052/v1/models` 查询就绪模型。列表只返回 `qwen3-asr`，旧模型名 `qwen3-asr-energy` 和 `qwen3-asr-firered` 返回 404。设置 `--vad-model-path`（`QWEN_ASR_VAD_MODEL_PATH`）后，Realtime 自动断句和 HTTP 长录音共用 FireRed，权重加载失败时服务启动失败。省略目录时共用能量阈值 VAD。

### 文件与内嵌录音

三种 POST 请求都需要 `model`。支持 WAV、MP3、MP4/M4A、FLAC、Ogg 和 WebM，使用第一条音轨。可选 `stream=true` 通过 SSE 接收转写增量。请求无状态，仅返回语音原文。附带文本用作转写上下文，省略时沿用服务的 `--context`。

| 入口 | 输入 | 结果 |
| --- | --- | --- |
| `/v1/audio/transcriptions` | multipart `file`，可选 `language`、`prompt`、`chunking_strategy=auto` 和 `response_format` | 默认 JSON 的 `text`，非流式也支持 `response_format=text`。流式事件是 `transcript.text.delta` 和 `transcript.text.done` |
| `/v1/chat/completions` | `messages` 中的用户内容块 `{"type":"input_audio","input_audio":{"format":"wav","data":"<Base64>"}}`，文字块类型为 `text` | `choices[0].message.content`，流式读取 `choices[0].delta.content`，成功以 `[DONE]` 结束 |
| `/v1/responses` | `input` 消息列表中的用户内容块 `{"type":"input_audio","audio_url":"data:audio/wav;base64,<Base64>"}`，文字块类型为 `input_text`，可选 `instructions` | SDK 的 `output_text`，流式从 `response.created` 开始，读取 `response.output_text.delta`，以 `response.completed` 中的完整结果为准 |

Chat 和 Responses 每次只接受一段内嵌录音。支持 user、system 和 developer 文本。Responses 也接受 `data:audio/pcm;base64,...` 的单声道 PCM16LE，需要在同一内容块设置 `"format":{"type":"audio/pcm","sample_rate":16000}`，采样率范围 8000–48000 Hz。远程 URL、文件 ID、多轮存储、工具调用、时间戳和 logprobs 等未支持参数返回 400。

文件上限 256 MiB、7200 秒。内嵌音频上限按 Base64 编码后 50 MiB、解码后 1200 秒检查。两项限制都需满足。建议长会议使用文件上传。PyAV 将音频转换为 16 kHz 单声道 PCM16，按实际采样点检查长度。30 秒内直接识别，超过 30 秒时使用实例的 VAD，连续语音每 20 秒切分，按原顺序拼接。长录音完全静音时返回空文本。

上传文件与长录音解码结果使用系统临时目录，按并发预留空间。最大文件解码期间每个请求可能同时持有 256 MiB 输入和约 220 MiB PCM。上传、解码、全部分段及响应占用一个共享的 `--max-inflight` 名额。单段推理使用 `--request-timeout`（默认 180 秒），整次 HTTP 转写使用 `--http-request-timeout`（`QWEN_ASR_HTTP_REQUEST_TIMEOUT`，默认 10800 秒）。长录音客户端需相应延长超时。

超出大小或时长返回 413，容量不足或中文输出超限返回 429，引擎不可用返回 503，超时返回 504。SSE 已开始时，Chat 和文件转写报告 `error`，Responses 报告 `response.failed`。若未收到成功的结束事件，应将此次转写判为失败。

### Realtime WebSocket

连接 `ws://127.0.0.1:50052/v1/realtime?intent=transcription`。默认发送标准事件，追加 `&x_aha=v1` 启用 AHA 物理语音段和轮次事件。收到 `session.created` 后发送配置，例如手动提交模式使用以下消息。

```json
{
  "type": "session.update",
  "session": {
    "type": "transcription",
    "audio": {"input": {
      "format": {"type": "audio/pcm", "rate": 16000},
      "transcription": {"model": "qwen3-asr", "language": "zh"},
      "turn_detection": null
    }}
  }
}
```

等 `session.updated` 后发送 `input_audio_buffer.append`，字段 `audio` 为 16 或 24 kHz 单声道 PCM16LE 的 Base64。手动模式发送 `input_audio_buffer.commit` 提交。省略 `turn_detection` 时默认 `server_vad` 自动断句。`input_audio_buffer.clear` 清空尚未提交的音频。每次断句或提交后按 `item_id` 归并 `conversation.item.input_audio_transcription.delta` 和 `completed` 或 `failed`。WebSocket 断开会取消剩余任务，发送完毕后需在连接上等到终稿。

### 命名软提示

CUDA 实例启动时用 `--soft-prompt-file /path/to/prompts.safetensors` 或 `QWEN_ASR_SOFT_PROMPT_FILE` 加载 Richiamo 导出的张量。每个张量名可作为提示名称，例如 `names`。向量需使用同一底座训练，张量形状为 `[虚拟 token 数, 模型隐藏维度]`。Qwen3-ASR-0.6B 的隐藏维度为 1024。

- **UxSpeech gRPC** 把 `<soft-prompt names>` 放在 `RecognitionConfig.hotwords` 的第一项，其余项目继续作为文本热词。
- **Realtime WebSocket** 标准连接和开启 `x_aha=v1` 的连接都可把 `<soft-prompt names>` 放在 `session.audio.input.transcription.prompt` 的第一行，例如 `"<soft-prompt names>\n张三 李四"`。后续行继续作为文本提示。手动提交和自动断句均使用当前会话选定的提示。音频缓冲区为空时可将 `prompt` 设为空字符串以清除提示。

启动时校验所有张量。选择器格式错误、实例未配置提示文件或名称不存在时，UxSpeech 返回 `INVALID_ARGUMENT`，Realtime 返回指向 `session.audio.input.transcription.prompt` 的 `invalid_request`。Realtime 更新失败时保留原会话配置。

### Python 客户端

[示例](../examples/openai_asr.py)使用 OpenAI Python SDK 调用五个入口。加 `--aha` 时再用 `aha-python` 运行一次手动提交。SDK 仅用于客户端和集成测试。可用当前环境的 pip 安装本地 wheel，路径按实际产物调整。

```bash
python -m pip install /path/to/aha_python-0.1.1-py3-none-any.whl
python examples/openai_asr.py data-bin/2026-10-14/rita.wav --aha
```

## 中文正文输出保护

`--max-chinese-tokens-per-second`（`QWEN_ASR_MAX_CHINESE_TOKENS_PER_SECOND`）默认 `10`，设为 `0` 关闭。
单请求预算为 `音频采样点数 × 配置值 // 采样率`，例如 5.13 秒允许 51 个正文 token；极短音频预算可以为 0。这里按输入音频时长计算，与解码速度无关。

自动识别完整输出 `language Chinese<asr_text>` 后启用；指定 `zh/Chinese` 时直接保护正文，并兼容模型回显前缀。
未知语言、英文及其他语言不启用该限制。中文正文中的标点、空格和夹杂英文也按真实模型 token 计数，不能将其等同于汉字个数。
语言前缀和结束控制 token 不计入正文，重复清理不会返还预算。原有 `--max-new-tokens` 仍是全部生成内容的硬上限，两者同时有效。

超过预算时立即取消对应生成请求，当前超限分片不下发；已发送的中间结果不撤回，也不再发送成功的 `is_final=true`。
RPC 返回 `RESOURCE_EXHAUSTED`，详情以 `CHINESE_OUTPUT_TOKEN_LIMIT_EXCEEDED` 开头，与容量不足的错误详情区分。客户端应将此请求视为失败，不能把此前中间结果当作完整转写。
恰好达到预算后正常结束仍算成功；异步引擎可能已有在途生成结果，但超限分片不会下发。

## 验证入口

基础检查与完整测试入口：

```bash
poetry check
poetry run python -m qwen_asr.commands.app serve --help
poetry run python -m unittest discover -s tests -v
```

`tests/unit/` 检查配置、音频格式、导入边界、模型公共逻辑与文本。`tests/integration/` 检查假引擎、真实 gRPC、HTTP、WebSocket 传输和生命周期。OpenAI 和 AHA 客户端联调分别要求安装对应 SDK。`tests/backends/` 检查平台实现。
按改动选择相关测试。完整测试中的部分用例依赖 Torch、vLLM、匹配的 Ascend 版本或显式硬件开关，先查看用例及 [runtime.py](../tests/runtime.py)；分别记录通过、失败、跳过和未执行。
假引擎测试与跳过项不能替代实机模型验收。

已有服务可执行完整识别检查，显式指定服务地址和单声道 PCM16 WAV：

```bash
poetry run python scripts/check_asr.py \
  --server 127.0.0.1:50051 --audio /path/to/sample.wav --requests 1
```

按任务选择以下脚本，先读脚本的输入和运行环境假设，再运行：

- [validate_asr_service.py](../scripts/validate_asr_service.py)：容量、取消、deadline 和后续请求恢复；`--capacity` 要匹配服务配置，当前完整转写断言绑定 `rita.wav`，更换语料时需使用相应预期。
- [benchmark_asr.py](../scripts/benchmark_asr.py)：含 Ascend 包版本与 `npu-smi` 采集假设，不能直接当作 CPU/CUDA 通用基准。
- [benchmark_ascend310p.py](../scripts/benchmark_ascend310p.py)、[validate_ascend310p.py](../scripts/validate_ascend310p.py)：310P 专用测量与验证。

真实对照先固定代码 revision、运行栈、设备、权重与输入校验值、负载、预热、采样方式和验收门槛，再运行基线与候选。
保留每轮及失败请求，改变测量方法时双方重跑。历史任务的性能阈值不自动适用于新任务。
原始日志、音频、JSON/CSV 和 profiler 输出默认放入被忽略的 `outputs/`；用户指定交付位置时按任务要求保存。

## 验证记录

截至本轮文档整理，最近一次架构重构的真实模型对照覆盖 CUDA CU128、A100、Qwen3-ASR-0.6B：基线 `713802d`、候选 `c91ec98`，使用相同 vLLM 0.14.1 / Torch 2.9.1 运行环境，对有限的重复音频、并发 1/4 验证了输出与该次性能门槛。
就绪、容量、取消、deadline 和正常退出有对应记录；引擎强杀验证使用 `0157645`。原始记录保存在 Git 提交 `ab1af60`。
这不构成混合语料准确率、长稳态或所有输入长度的证明；CPU、CU130、910B、310P 未完成该重构的实机模型复验，旧 NPU 报告不能证明新源码。

A100 PCIe 40 GiB / Qwen3-ASR-1.7B BF16 的 CUDA 细粒度优化以 `0b2c485` 为基线、`51a0111` 为优化核心完成实测。4/8 槽、并发 1/满槽、三种输入的 16,128 个测量请求逐请求输出一致、错误为 0；12 个场景吞吐提升中位数 8.24%。8 槽满载英文吞吐持平、P95 上升 3.48%，其余场景 P95 下降。关闭缓存的持续负载下，4/8 槽设备峰值从 6.39/8.22 GiB 增至 6.51/8.54 GiB，KV 保持 672/1344 MiB。旧有限缓存测试的 5.52/6.27 GiB 不适合作为持续负载上限；方法、显存分解与限制见 [CUDA 部署说明](../deploy/cuda/README.md#a100-40-gib-实测)。

中文正文保护核心 `3211aa2` 及配套 CLI 在同一 A100 / 1.7B 环境验证：默认 10 时，中英文自动识别和指定语言的输出均与关闭保护一致；设为 1 时，约 5.13 秒中文在观察到第 6 个正文 token 时超过 5 token 预算并返回错误，无成功 final。约 15.05 秒英文生成 45 个正文 token 仍正常结束，确认未应用中文预算。
另验证了关闭中间结果、中英文四路混合并发、超限后中文请求恢复；实例退出后端口释放、GPU 0 恢复 4 MiB。原始 token、RPC 结果、运行清单和测试日志位于本地 `outputs/chinese-output-limit/`。
默认值只在这些有限样本上检查了未误截断，尚未完成广泛语料校准或 CPU/NPU 实机验证。

日期报告、一次性分析脚本及原始数据已从当前文档目录移除，保留在 Git 历史中。可只读查看，无需切换或覆盖工作区：

```bash
git log --all --oneline -- docs/
git show ab1af60:docs/architecture-refactor-20261105.md
git ls-tree -r --name-only ab1af60 docs/
```

后续仅在产生新的有效结论时更新本节的 revision、范围与限制；需要完整实验交付时按任务约定保存材料。

## AHA gRPC 连续转写

`/aha.grpc.v1.AhaRealtime/Connect` 与 UxSpeech 共用 `--port`。实例以明文 HTTP/2 提供 gRPC，部署网关可终止 TLS。对应协议及编解码映射源自 audio-harness 的 `038d832`。在上游 Python 环境中，将 `grpc.aio.insecure_channel(target)` 传给 `AhaGrpcClient` 即可直连。WebSocket 客户端可直连 [Realtime 入口](#realtime-websocket)。

1. 建立双向流，metadata 传 `intent=transcription`。gRPC 的 AHA 扩展默认 v1。收到 `session.created` 后发送 `session.update`。
2. 配置 `session.type=transcription` 和 `audio.input.format={type: "audio/pcm", rate: 16000}`，也支持 24000 Hz、单个 `language` 和 `prompt`。`audio.input.transcription.model` 只接受 `qwen3-asr`，省略时使用同一名称。等 `session.updated` 回显有效配置再发音频。其他模型名返回 `model_not_found`，可在原连接纠正。
3. 每个 `input_audio_buffer.append.audio` 携带完整 PCM16LE 样本。自动模式按语音段发送标准起止、AHA 物理段起止与轮次完成事件。长句以约 20 秒为界分段。收到 `input_audio_buffer.committed` 后，按 `item_id` 归并正式转写 delta 和 completed/failed；边界毫秒数相对本次连接的全部输入。
4. 设 `turn_detection: null` 后由客户端 commit。一轮手动提交可以拆为多个 20 秒内部识别块，归入同一 item。未提交手动缓冲最多 4 MiB。clear 丢弃尚未提交的音频。发送完可半关闭输入并继续读取，直到所有已提交项收尾。
5. 自动模式显式提交纯静音返回 `input_audio_buffer_commit_no_speech`，空提交或已自动提交的重复提交返回 `input_audio_buffer_commit_empty`。错误携带请求的 event_id，参数错误提供字段路径。首版支持物理 VAD，语义 VAD 和降噪配置返回配置错误。

能量 VAD 使用 20 ms 帧、−35/−45 dBFS 双阈值、60 ms 起音、300 ms 尾静音、200 ms 前置缓冲。FireRed 模型与前端源自 fireredvad 的 `be066d2`，默认 FP32 CPU，也可用 `--vad-device cuda:N`。实例最多容纳 128 个连续会话，每条会话最多排队两项已提交音频。与 UxSpeech 共享的 ASR 容量由 `--max-inflight` 控制。Worker 退出时会话收到故障，实例回收 ASR 和 IPC，由部署系统重启。正常关闭日志含 VAD 批大小分布、剩余会话数及在途 PCM 峰值。

真实模型回归使用本地参考录音和指定权重。在仓库根目录执行：

```bash
QWEN_ASR_TEST_VAD_MODEL=/models/firered-vad-stream \
QWEN_ASR_TEST_VAD_DEVICE=cpu \
  poetry run python -m unittest tests.integration.test_firered_stream -v
```

将 `QWEN_ASR_TEST_VAD_DEVICE` 改为 `cuda:0` 可在分配的 CUDA 卡上运行同一组用例。参考录音 `rita.wav` 的 16、24 kHz 版本在两个交错会话中分别与上游 `be066d2` 对照，CPU 与 CUDA 的语音起止和已确认音频位置均与上游一致。

### 8 路实时回放实测

2026-11-30，在一张 A100 PCIe 40 GiB 上运行 Qwen3-ASR-0.6B BF16、vLLM 0.14.1、Torch 2.9.1，ASR 配置为 4 个生成槽和 `--max-inflight 8`。每路用上游 AHA 客户端按实时速度发送 100 ms 音频包，将 5.13 秒中文录音加 1 秒静音重复 20 次。每轮先预热，表中延迟从客户端收到 `input_audio_buffer.committed` 算起，起止检测的等待时间在此之前。

| VAD 和代码版本 | 墙钟时间 | 输入音频 | 完成条目 / 错误 | 首个 delta P50 / P95 / P99 | completed P50 / P95 / P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU 能量，`1615984` | 122.64 s | 980.79 s | 320 / 0 | 152 / 234 / 242 ms | 204 / 267 / 276 ms |
| FireRed 与 ASR 同卡，`918ba71` | 122.66 s | 980.79 s | 320 / 0 | 147 / 245 / 262 ms | 206 / 280 / 291 ms |

两轮均跟上了 8 路发送节奏。能量轮和 FireRed 轮的 gRPC / protobuf 版本不同，数据分别记录各自配置在该录音上的表现。另以 CPU FireRed 验证 1、4、8 路，8 路回放 30.72 秒、完成 80 个条目、错误 0。以上结果覆盖重复短音频负载，尚未测量最大并发、长时间运行和混合语料识别率。
