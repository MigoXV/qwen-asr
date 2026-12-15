# ASR 架构与责任边界

## 模块与调用链

```text
src/qwen_asr/
├── commands/app.py       # Typer 参数、环境变量和日志入口
├── application.py        # 配置解析、组件组装、就绪、监督与关闭
├── configs.py            # 公共类型化配置
├── servicer/             # gRPC、HTTP、WebSocket 传输与共享配额
├── vad/                  # 连续转写 VAD 进程、异步客户端及两种检测器
├── inferencers/          # 音频、语言、提示词、预处理与流式文本解析
├── engines/              # 公共异步生成契约与 vLLM 适配
├── models/
│   ├── qwen3_asr/        # 配置、Processor、长度与位置公式
│   └── vllm/             # 共享模型、权重加载和多模态处理
├── backends/
│   ├── base.py           # 组装契约与公共配置计算
│   ├── registry.py       # 固定映射、延迟加载和实际设备校验
│   ├── vllm_plugin.py    # vLLM 自有子进程中的注册入口
│   ├── cpu/             # CPU 组装策略
│   ├── cuda/            # CUDA 组装、A100 投影及编码器执行图
│   ├── ascend_910b/     # 910B 配置、Worker、模型扩展和 kernel
│   └── ascend_310p/     # 310P 配置、Worker 和编码器适配
└── protos/               # protobuf 与 gRPC 的 Python 生成代码
```

协议源码位于仓库根目录的 `protos/`。

启动时按 `CLI → Application → Backend 选择与配置 → 组件组装 → 预热 → gRPC 和 HTTP 监听` 的顺序执行。
各入口的音频段均经过 `ASRPipeline → VLLMInferencer → VLLMEngine → vLLM`。

`backends` 决定平台使用什么组件、默认配置和优化；`engines` 封装共同的生成、abort、故障通知与关闭机制。
Backend 在启动时参与组装，不额外包在每个请求外层。

## 复用与隔离

公共 Engine、模型、Pipeline 和服务不导入具体 Backend；Backend 之间不互相导入。
平台模块延迟加载，CPU/CUDA 的导入链不加载 NPU 实现。应用在导入 vLLM 前确定 Backend，插件把同一注册选择传递到 vLLM 自有子进程。

CPU 使用共享模型；CUDA 继承该模型，仅为 A100 的已验证 BF16 矩阵形状选择小批量投影算子和编码器执行图；910B 扩展共享模型的 NPU 注意力、RoPE 和图执行；310P 保留上游模型与 Processor，插件不覆盖其注册。
没有实现差异时复用现有类，不创建平台空子类。Transformers 仍用于配置和 Processor，推理执行统一走 vLLM。

CUDA 专用投影保留原参数与加载逻辑，使用 FP32 累加、BF16 输出；大批量、偏置或未验证形状使用原计算方法。编码器图只缓存执行资源：重复出现的精确形状最多保存 4 个，输入与窗口边界每次更新，返回输出副本以隔离 vLLM 多模态缓存。`enforce-eager` 禁用编码器图。

## 配置权威

公共配置类型位于 `configs.py`；平台 `configure` 负责默认值与静态能力约束，`application.resolve_configuration` 处理平台配置与服务容量的衔接。
CPU/CUDA 共用的参数由 `backends/base.py` 维护；CUDA Backend 按模型结构、并发槽和上下文长度精确计算 KV 池，并将 RPC 接纳容量及图捕获规模限制到生成槽数。CLI 和程序入口使用同一解析路径，构建引擎时不静默过滤不支持的参数。

Worker 和 kernel 校验实际工具链、设备、模型、形状和图缓冲所有权。共享模型接收显式配置，不自行读取环境变量。
插件仅在 `QWEN_ASR_BACKEND` 已选定时注册对应实现并验证设备，避免影响同环境中的其他 vLLM 应用。
运行栈版本与构建材料的权威位置见[运维说明](operations.md#运行环境)。

## 请求与生命周期

Application 创建一份 `ServiceResources`，为 gRPC、HTTP 和 WebSocket 提供同一 Pipeline、模型目录、VAD 客户端、推理和实时会话配额。传输层分别处理 protobuf、multipart、JSON、SSE 和 WebSocket。Pipeline 使用普通 Python/NumPy 数据，统一维护单段音频规则、提示词和结果解析。vLLM 拥有设备张量、Engine Core、Worker 和调度。

`servicer/http/` 将文件、Chat 和 Responses 请求归一为一段录音与上下文。`inferencers/recording.py` 在现有预处理池内用 PyAV 分帧解码，按实际采样数检查时长。长录音的 PCM 存入临时文件，通过 `vad/segments.py` 按语音边界切分。HTTP 整个请求占用一个推理名额，逐段复用，不为各段重复申请。

gRPC 与 WebSocket 复用 `servicer/realtime/` 的会话时间轴、PCM 缓冲、段队列及事件。收音和识别并行，每个已提交的识别任务使用共享推理配额。VAD 子进程通过实例私有的 ZeroMQ IPC 接收原始 PCM，以会话 ID、序号及 worker generation 关联请求。每条会话按序提交，FireRed 按特征和缓存形状合批。

Engine 的增量事件保留文本及真实 token ID。Inferencer 的请求准备结果分开保存引擎输入、音频采样信息和指定语言；中文正文预算在 ASR 层按原始 token 计数，超限关闭生成流并抛出领域错误，gRPC 仅负责状态映射。

Pipeline 把音频解码与 `Inferencer.prepare` 合并成一次有界 CPU 提交，随后以协程驱动生成。
Backend 可声明经过对应平台测量的轻量准备预算；当前 CUDA 对已预热、符合预算的输入内联准备，其余输入及 CPU/NPU 使用线程池。预算以代码为准。
取消等待不会强杀已执行的线程，实际完成前仍占用预处理容量，迟到结果丢弃。

UxSpeech RPC 容量覆盖读取、预处理、生成与响应；deadline 使用单调时钟，取客户端 deadline 与服务超时的较小值。
请求取消或超时会关闭生成流并 abort 对应请求，不增加跨请求音频会话状态。

Application 拥有线程池、引擎、服务、信号和监督任务。模型初始化后跑通静音音频的完整 Pipeline，成功才监听；预热失败或超时退出，停止事件可取消异步预热。
关闭顺序为 HTTP 停止 → gRPC drain → 停止监督任务 → ASR 引擎和 VAD Worker 关闭 → 线程池回收。先关闭 gRPC 再取消 termination waiter，避免破坏其内部 shutdown future。
同步 vLLM 初始化留在启动阶段；设备对象和 socket 不跨线程迁移。
引擎故障使应用退出，由 systemd/容器决定重启；永久阻塞的第三方线程需由外部编排整体终止。

## 修改位置

| 变更 | 主要责任位置 | 重点验证 |
| --- | --- | --- |
| 音频、提示词、文本 | `inferencers/` | 输入边界、解析、四平台一致语义 |
| 协议与容量 | `servicer/` | 状态、deadline、流关闭和请求隔离 |
| 生成与取消 | `engines/` | abort、故障传播、幂等关闭 |
| 启动与退出 | `application.py` | 预热、启动失败、资源回收 |
| 平台配置与优化 | 对应 `backends/` | 导入隔离、数值、权重、图和设备验证 |

新增平台先实现固定 Backend、组件选择和独立运行栈，复用共同链路。扩展公共抽象需有实际共享行为作为依据。
测试与真实运行验证入口见[运维说明](operations.md#验证入口)。
