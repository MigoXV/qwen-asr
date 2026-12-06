# 项目开发约定

## 工作方式

- 从仓库根目录操作；Python、测试及工具命令使用 `poetry run`。README 使用中文。
- 修改前阅读相关入口、直接调用方和已有测试，沿当前调用链确定责任位置。目录与边界见 [architecture.md](docs/architecture.md)。
- 优先最小必要修改；不顺带引入框架、依赖、CI 或无关重构。已有用户改动应保留，暂存和提交只包含本次工作。
- 兼容范围由本次需求和实际调用方决定。删除或改变 CLI、导入路径、配置和协议前先查消费者，不能沿用某次历史重构的破坏性变更授权。

## 架构与配置

- 平台默认值、组件选择和优化归 `backends/`；共同生成与取消机制归 `engines/`。公共模型、Engine、ASR 流程和服务不导入具体 Backend，Backend 之间不互相导入。
- 有共同实现时复用类和函数；平台差异留在对应目录。CPU/CUDA 复用共享模型，910B 扩展共享模型，310P 保留上游模型与 Processor。
- 应用复用 vLLM 异步接口，以协程和有界 CPU 线程池处理服务工作。ASR 设备执行、调度和框架子进程归 vLLM。连续转写的 VAD Worker 由 Application 独立启动和监督，VAD 会话状态、IPC 和批执行归 `vad/`。
- 配置类型看 `src/qwen_asr/configs.py`，默认值和静态平台约束看 Backend `configure`，实际设备与图资源约束看 Worker/kernel。共享模型接收显式配置；不增加环境变量解析或静默丢弃参数。
- 运行栈和构建约束以 [operations.md](docs/operations.md#运行环境) 指向的部署材料为准。公共 Poetry 锁文件不统一管理互斥的硬件运行栈。

## 验证与提交

- 按行为和风险选择现有测试；入口与环境条件见 [operations.md](docs/operations.md#验证入口)。不为低影响文档修改强制实机测试，也不以假引擎测试替代平台模型验收。
- 明确报告通过、失败、跳过、未执行及原因。缺少对应运行环境时保留验证缺口，不更换目标栈或放宽断言来制造通过。
- 模型、kernel、图执行及性能变更需匹配目标运行栈的验证；测量方法和验收门槛按任务确定，不继承历史实验的固定阈值。
- 原始日志、音频、压测和 profiler 输出默认放入被忽略的 `outputs/`。长期文档只保留有范围与 revision 的有效结论；用户明确要求的交付位置优先。
- 协议修改使用 `scripts/run_grpcio_tools.sh` 中的生成入口，在匹配的工具环境执行；不手改生成代码。
- 完成可独立审阅的一部分并通过相应检查后分批提交，提交信息说明目的。交付前执行 `git diff --check`；依赖或包元数据变更还需 `poetry check`。

## 项目技能

按任务读取对应技能，跨层任务可组合使用；无需为简单改动加载全部技能。

| 任务 | 技能 |
| --- | --- |
| CLI、应用生命周期、gRPC、公共 ASR 流程 | [qwen-asr-change](.agents/skills/qwen-asr-change/SKILL.md) |
| 平台配置、模型差异、Worker、kernel、运行栈 | [qwen-asr-backend](.agents/skills/qwen-asr-backend/SKILL.md) |
| 真实模型、服务故障和性能对照验证 | [qwen-asr-validate](.agents/skills/qwen-asr-validate/SKILL.md) |
| 文档结构、历史材料、开发约定和项目技能 | [qwen-asr-docs](.agents/skills/qwen-asr-docs/SKILL.md) |
