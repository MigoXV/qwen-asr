---
name: qwen-asr-change
description: 修改本仓库 Qwen-ASR 的 CLI、应用生命周期、gRPC 适配或公共 ASR 流程时使用。平台模型、Worker、kernel 和运行栈改动使用 qwen-asr-backend；纯文档修改不触发此技能。
---

# 修改公共服务链路

先遵循 [AGENTS.md](../../../AGENTS.md)，按需阅读[架构](../../../docs/architecture.md)。下述代码路径和命令均相对仓库根目录。

## 确定修改位置

沿 `commands/app.py → application.py` 查看配置与组装；请求沿 `servicer/ → inferencers/pipeline.py → inferencers/vllm.py → engines/vllm/engine.py` 查看。源码均位于 `src/qwen_asr/`。
阅读目标模块的直接调用方、返回值消费者和已有测试，再决定改动。

| 行为 | 主要修改位置 | 相关测试入口 |
| --- | --- | --- |
| CLI、环境变量、类型化参数 | `commands/app.py`、`configs.py`；平台默认值回到 Backend | `tests/unit/test_cli_configuration.py` |
| 组装、预热、信号、故障、退出 | `application.py` | `tests/integration/test_async_lifecycle.py`、`test_grpc_application.py` |
| RPC 输入、容量、deadline、错误状态 | `servicer/` | `tests/integration/test_servicer_*.py`、`test_grpc_application.py` |
| 音频、语言、提示词和输出文本 | `inferencers/` | `tests/unit/test_parse_asr_output.py`、`test_repetition_cleanup.py`、`tests/integration/test_inferencer_engine_boundary.py` |
| 生成、abort、关闭与故障通知 | `engines/` | `tests/integration/test_vllm_engine.py` |

表内省略目录的测试文件与同一格前一文件同目录。以现有代码与测试为准，不为适配变更增加空包装层。

## 实现时保留的行为

- CLI 和程序入口共用 `application.resolve_configuration`；公共配置不重新解释平台默认值，不吞掉 vLLM 参数不兼容错误。
- gRPC 只处理协议与传输。整段音频输入规则和文本语义在公共 Pipeline/Inferencer 中保持一份。
- 预处理的一次有界提交涵盖解码和 `prepare`；生成使用异步流。需要改变内联准备策略时由对应 Backend 声明，并给出该平台测量依据。
- RPC 容量覆盖完整请求；取消已执行线程的等待不释放其容量，直到实际工作完成。关闭异步生成流需传播 abort，并验证后续请求不受影响。
- Application 统一拥有资源，前端预热成功后才监听。启动中途失败也须回收已创建资源；先关闭 gRPC 再取消 termination waiter。

本次需求涉及公共 API 变化时，查明 CLI、脚本、插件入口及协议消费者，按实际兼容要求实施迁移。仅在协议发生变化时执行生成流程。

## 验证与交付

选择表中对应测试及直接消费者测试；涉及依赖边界时加上 `tests/unit/test_architecture.py`。
例如配置修改可在根目录运行：

```bash
poetry run python -m unittest tests.unit.test_cli_configuration tests.unit.test_architecture -v
poetry run python -m qwen_asr.commands.app serve --help
```

这些测试不能证明真实模型或设备行为。涉及目标运行栈的验证入口见[运维说明](../../../docs/operations.md#验证入口)。
补充能捕获行为回退的测试，避免只复述实现；按独立行为分批提交，说明改动、验证结果与未覆盖范围。仅当使用方式或责任边界变化时同步相应文档。
