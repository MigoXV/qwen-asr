---
name: qwen-asr-backend
description: 开发或修复本仓库 Qwen-ASR 的 CPU、CUDA、Ascend 910B/310P 后端，包括平台配置、组件注册、模型差异、Worker、kernel、图执行及硬件运行栈集成时使用。
---

# 开发平台后端

先遵循 [AGENTS.md](../../../AGENTS.md)，阅读[架构](../../../docs/architecture.md)中的复用与配置边界。下述路径均相对仓库根目录。

## 追踪平台组装

从 `src/qwen_asr/backends/registry.py`、目标目录的 `backend.py` 追踪 `configure`、模型和 Processor 入口，再看 `vllm_plugin.py` 的注册以及 `application.py` 的实际组装。
涉及设备执行时继续读对应 Worker、模型调用方和 kernel，确认权重、张量、缓存与图缓冲分别由谁持有。

| 平台 | 复用方式 | 平台差异位置 |
| --- | --- | --- |
| CPU/CUDA | `models/vllm/` 共享模型与 `backends/base.py` 的公共配置 | 各自 `backends/cpu/`、`backends/cuda/` |
| 910B | 扩展共享模型 | `backends/ascend_910b/` |
| 310P | 上游模型与 Processor，保留原注册 | `backends/ascend_310p/` |

表中路径均位于 `src/qwen_asr/`。先确认共享行为，再抽取公共函数或类；没有差异时直接复用，避免复制整套模型或引入空子类。
平台实现不互相导入，共享模型/Engine 不反向导入具体平台。注册保持延迟加载，设备/SoC 不匹配应明确失败。

## 配置、运行栈与实现

- 平台默认值、优化开关及静态组合约束在对应 `configure` 维护；Worker/kernel 保留实际版本、设备、形状和资源校验。
- 沿显式配置把平台选项传入模型；共享模型不读取环境变量，不在不同层重复解析同一开关。
- 先核对[运行栈权威来源](../../../docs/operations.md#运行环境)及现有补丁。CPU/CUDA 以 Dockerfile 基础镜像为准；Ascend 还需核对 constraints、源码 revision/校验与安装步骤。
- 修改 vLLM 兼容处理时检查目标栈实际 API，把必要差异留在明确适配位置；不通过过滤参数或捕获所有异常掩盖不兼容。
- 模型变更需核对权重名称与加载范围、dtype/device、音频长度、位置编码、mask、KV 及图捕获约束。复用共同公式时保持各平台数值语义。
- kernel/图优化保留数值参考实现和缓冲所有权检查，明确支持的模型、形状和版本；不因一个平台成功而默认开启其他平台优化。

运行栈调整按当前任务授权实施，不顺带升级其他平台、驱动或共用环境；上游补丁保持可应用且字节完整。

## 验证与交付

先跑配置、插件与导入边界测试，再选目标 `tests/backends/` 中的数值、Worker 和图测试。示例：

```bash
poetry run python -m unittest tests.unit.test_cli_configuration tests.unit.test_architecture -v
```

平台测试需先检查用例的运行栈/硬件条件。涉及模型、权重、kernel 或图执行时，应在目标运行环境验证实际输出、资源与相关负载；缺环境时明确记录未完成项。
真实验收方法见[运维说明](../../../docs/operations.md#验证入口)，不要用其他平台或旧 revision 的结果替代。
交付说明共享部分和平台差异各改了什么、验证了哪些平台及还有什么限制，按可独立审阅的变更分批提交。
