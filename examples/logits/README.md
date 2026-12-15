# 电力电子 ASR 概率对照

总览页 `/` 读取预先计算好的报告，支持按样本类型筛选和浏览器打印。样本详情可以试听录音，查看两组整句 Top 10、同一候选的双条件评分，以及参考转写每个 token 位置的分布变化。`/compare` 支持文件上传和浏览器录音，可编辑术语上下文，并选择快速对照或可取消的详细分析。

[Figma 可编辑设计稿](https://www.figma.com/design/gQL3i0empoL8lsI2s4T3bj)

## 本轮实测

在 `ulang223` 的 A100 GPU 2 上，用 Qwen3-ASR-1.7B、FP16、vLLM 0.14.1 跑完 20 条验证录音。缓存位于仓库的 `outputs/logits/validation/`。

| 指标 | 空上下文 | 术语上下文 |
| --- | ---: | ---: |
| 目标术语命中 | 10 / 16 | 16 / 16 |
| 字符错误率 | 1.52% | 0.76% |
| 对照样本出现词表误插入 | 0 / 4 | 0 / 4 |

例如「米勒钳位」中的「钳」，在相同参考前缀下从候选第 2 位升到第 1 位，原始 token 概率从 **0.35%** 到 **56.19%**。整段按字符错误数比较，5 条改善，15 条持平。每条样本的人工标注、概率和命中结果可在报告中核对。这是固定权重下的上下文实验，结论覆盖本次样本和词表。

新版详细缓存覆盖 20 条录音的 845 个参考 token 位置。整句 Top 10 的平均概率质量从 **83.65%** 到 **86.47%**，参考转写的总信息量从 **192.092 bit** 降到 **182.767 bit**。其中 11 条参考转写的信息量下降，9 条上升。平均预测熵从 **0.0678** 降到 **0.0614 bit**，两组全词表分布的平均 JS 散度为 **0.0068 bit**、平均 TV 距离为 **0.0154**。

「米勒钳位」样本的一条整句候选从 **0.198%** 到 **24.319%**，由未进入空上下文 Top 10 升到术语上下文第 1。该样本两组各自的 Top 10 概率质量从 **96.229%** 到 **93.563%**，体现候选覆盖和正确路径概率可以分开变化。[样本 12 整句对照](https://192.168.0.223:8091/samples/sample-12#sentence-candidates)

## 打开报告

以下命令从仓库根目录运行。构建需要 Node.js 与 pnpm，服务需要 Poetry。当前机器的仓库 Poetry 环境已包含 FastAPI 和 Uvicorn。独立安装网页环境时也可执行 `poetry -C examples/logits install`，再使用该环境运行下文的 Python 入口。

```bash
pnpm --dir examples/logits/src/web install --frozen-lockfile
pnpm --dir examples/logits/src/web run build

PYTHONPATH="$PWD/examples/logits/src" poetry run python -m asr_logits_demo.commands.app serve \
  --report outputs/logits/validation/report.json --port 8091
```

访问 [网页总览](http://127.0.0.1:8091/)。这种启动方式只读取已有报告文件和录音，可以离线展示，不需要 GPU 或访问 Hub。要搬到另一台受控机器展示，将 `report.json` 和同目录的 `audio/` 一起复制过去。

## 启用现场推理

在已准备好 Torch 2.9.1／CUDA 12.8／vLLM 0.14.1 的 Poetry 运行栈上，首次把上游模型适配层和本 demo 的 vLLM 插件安装到独立目录。下面的命令复用当前 CUDA 运行栈，不向根项目安装 Python 包。机器还需要 FFmpeg 和可见的分配设备。

```bash
mkdir -p outputs/logits/runtime
poetry run pip install --no-deps --target outputs/logits/runtime \
  ./examples/logits qwen-asr==0.0.6 accelerate==1.12.0 nagisa==0.2.11 \
  soynlp==0.0.493 DyNet38==2.2 six==1.17.0

export PYTHONPATH="$PWD/examples/logits/src:$PWD/outputs/logits/runtime"
export VLLM_PLUGINS=asr_logits_demo
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2
export ASR_LOGITS_MODEL=/workspace/model-bin/Qwen/Qwen3-ASR-1.7B

poetry run python -m asr_logits_demo.commands.app serve \
  --report outputs/logits/validation/report.json --host 192.168.0.223 --port 8091 \
  --cert /workspace/apps/samaya/model-bin/ca/server.crt \
  --key /workspace/apps/samaya/model-bin/ca/server.key
```

从内网打开 [实验总览](https://192.168.0.223:8091/) 或 [现场对照](https://192.168.0.223:8091/compare)。HTTPS 复用 Samaya 证书。浏览器信任 Samaya 根证书 `samaya.cer` 后，可在现场对照页授权麦克风。

本机 GPU 2 的 UUID 为 `GPU-7e97882f-7657-c7f0-81a4-51b89170428b`。其他机器启动前按实际分配核对 GPU 映射。现场第一次提交音频才加载模型。现场录音上限 30 秒，上传大小上限 25 MB，现场结果留在当次页面。

## 生成缓存与对齐

先通过环境变量 `DEMO_HUB_USER`、`DEMO_HUB_PASSWORD` 提供内网 Hub 凭据。下载器采用账号会话读取固定 revision `e16dc6f4c4a0e2aed0d4df5a6489511db351f582`，只取验证集。它按种子 42 取 16 个不同的术语标签和 4 条未包含共享词表任一术语的对照录音。两组使用相同音频、模型、中文和贪心设置，区别是 system 上下文。目标术语命中按 NFKC 和大小写归一后的文本子串统计，字符错误率按去除标点和空白后的总编辑距离统计。

```bash
poetry run python examples/logits/fetch_validation.py --output outputs/logits/validation

poetry run python -m asr_logits_demo.commands.app capture \
  --detailed \
  --manifest outputs/logits/validation/manifest.json \
  --model "$ASR_LOGITS_MODEL" \
  --report outputs/logits/validation/report-v2.json
```

缓存报告与清单必须放在同一目录，样本音频保存在旁边的 `audio/`。确认新报告包含 20 条完整结果后，再以 `report-v2.json` 替换 `report.json`。详细分析耗时高于快速对照，网页按阶段显示进度。

### 概率与信息量口径

- 整句候选由有限束宽搜索发现。两组共享候选池，每个显示文本重新编码成统一 token 路径。整句概率由逐步条件概率相乘得到，计入模型规定的结束符。各组 Top 10 质量是其各自榜单的概率之和。共同候选集合为两榜并集，另有一桶保存剩余概率。
- 逐 token 分布是在相同参考前缀下读取 vLLM 的全词表原始 softmax。缓存用人工转写当共同路径，现场详细分析用空上下文的贪心转写。候选表为两组 Top 10 的并集加路径 token，两侧都显示该 token 的原始概率。
- Shannon 熵衡量下一 token 的不确定性。Jensen–Shannon 散度和总变差距离衡量分布移动。逐 token 指标使用全词表，整句指标使用「共同候选集合 + 其他」分桶。
- 路径信息量是各实际 token 的 `−log₂ p` 之和，等于整句路径概率的负以 2 为底对数。总览对录音等权平均整句 Top 10 质量，对参考 token 按位置加权平均熵和距离，并列出参考路径总信息量。熵的升降应结合参考信息量和实际转写一起解读。
- 整句榜单采用整句预填充复评分数，逐位置指标采用逐步请求的原始分布。FP16 下两种执行方式存在数值差异，每个对照指标内部使用同一种执行方式。

## 全量验证集与重点案例

全量复测从固定 revision 读取全部 28 个验证分片，逐个核对 Parquet 和音频的 SHA-256。167 条录音共用一份从验证集标签构造的 145 词术语表。每条保存两组贪心转写、参考整句 log 概率，以及同一参考转写前缀下的目标术语路径 log 概率。

本轮全量目标术语命中从 **111/167** 到 **133/167**，其中 27 条纠正、5 条退化。字符错误率从 **3.06%** 到 **2.46%**。「马格斯发生器 → 马克思发生器」的目标术语概率从 **0.167%** 到 **99.857%**。「ADS 一一五五 → ADS1115」的术语概率从约 **0.000003%** 到 **43.21%**，属于型号写法的纠正。

重点案例先要求空上下文漏掉目标术语、术语上下文命中。选取术语概率百分点增幅靠前的样本，并补入术语概率倍率最大和参考整句概率增幅最大的案例，去重后补满 6 条。只有入选录音再计算整句 Top 10 和逐 token 全词表分布。全量指标和入选样本在网页的「全量验证集筛选」入口分别展示。

```bash
full_dir=outputs/logits/validation-full
poetry run pip install --no-deps --target "$full_dir/deps" pyarrow
PYTHONPATH="$PWD/$full_dir/deps" poetry run python examples/logits/fetch_validation.py \
  --all --output "$full_dir"
poetry run python examples/logits/scan_validation.py \
  --manifest "$full_dir/manifest.json" --model "$ASR_LOGITS_MODEL"
```

扫描复用现场推理小节的 CUDA 和 `PYTHONPATH` 配置。全量结果保存在 `screening.json`，重点案例保存在 `highlights.json`。启动现场服务时附加 `--highlights outputs/logits/validation-full/highlights.json` 即可展示 [重点案例](https://192.168.0.223:8091/highlights)。

### 概率增幅 Top 20

新版首页从全部 167 条的扫描结果中，按术语联合概率的百分点增幅降序取前 20 条。榜单同时标注转写是否从未命中变成命中。已完成的详细分析会按音频校验值复用，其余样本补算整句 Top 10 和逐 token 分布。原 20 条缓存保留在 `outputs/logits/validation/`。

```bash
poetry run python examples/logits/scan_validation.py --top-ranked 20 \
  --manifest outputs/logits/validation-full/manifest.json --model "$ASR_LOGITS_MODEL"
```

完成后，将现场服务的 `--report` 和 `--highlights` 都指向 `outputs/logits/validation-full/top-20.json`。

`reference/` 保留从 `lx_test01` 的 Qwen3-ASR 工作树取回的两份源脚本，仓库基线 revision 为 `7c6daf7`。脚本保留当时的容器路径，跨机器对齐使用同目录的 `align_transformers.py`，为它传入相同的短 WAV 和本地模型目录。以 `124.m4a` 的 62.817–65.999 秒作为对齐输入，两台机器的 Transformers 转写及「歇」「吸」概率一致。原容器的 vLLM 0.14.0 在模型检查阶段遇到 FlashAttention/CUTLASS 导入错误。对齐结果和日志位于 `outputs/logits/alignment/`。
