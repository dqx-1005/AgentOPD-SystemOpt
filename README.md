# AgentOPD-SystemOpt

> 26秋 华东师范大学数据科学与工程学院 系统优化 课程项目2

本仓库保存ALFWorld决策上下文上的在线策略蒸馏系统优化代码、配置、复现说明和实验记录。实验在云端单卡GPU环境完成。

`src/`、`scripts/`、`configs/`和`tests/`是训练、数据处理、测量与检查代码；`data/turns.jsonl`是由云端专家轨迹适配得到的716条决策上下文；`results/`保存正式计时、V0阶段插桩、动作评估和4B→1.7B扩展的记录。

在仓库根目录快速检查，无需GPU：

```bash
python -m pytest -q
python scripts/summarize.py --results results/formal_20261205T123755Z
```

上述命令从现有记录复核结果。完整训练需要另行准备Qwen模型权重、ALFWorld游戏资产及匹配的GPU环境；重新推理动作质量还需要重新训练或取得adapter权重。原始专家轨迹在云端采集，不包含在当前仓库；仓库内已有的`data/turns.jsonl`可直接用于训练。下文列出环境、前置条件和逐步复现命令。

## 1. 复现范围

### 1.1 可以复现的内容

| 内容                                   | 入口                                                          | 产物                                                         |
| -------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------ |
| 四组端到端计时（V0/V1/V2/V3，各 3 次） | `scripts/run_benchmark.sh`                                    | 12 个 run 目录、`comparison.csv`                             |
| V0 阶段耗时分解                        | `scripts/profile_v0.py`                                       | `phase_steps.csv`、`phase_summary.csv`、`phase_summary.txt`  |
| 留出集单步动作评估                     | `scripts/train.py --save-adapter` + `scripts/eval_actions.py` | `accuracy.csv`、`per_episode.csv`、预测 JSONL、`summary.txt` |
| 4B→1.7B 的 V3 扩展                     | `scripts/train.py --variant v3`                               | `summary.json`、`gpu_metrics.csv`、`steps.jsonl`             |
| 已有结果复核                           | `scripts/summarize.py`                                        | 从各 run 的原始记录重新生成数值汇总                          |

### 1.2 不能直接复现或需要额外准备的内容

- **模型权重**：Qwen3-0.6B / 1.7B / 4B 需从 ModelScope 或 Hugging Face 下载到本地目录。仓库不包含权重。
- **ALFWorld 游戏数据**：`data/alfworld/json_2.1.1/` 及三个压缩包是外部资源；若从零采集，需要 ALFWorld 0.4.2、TextWorld 1.8.0 和对应游戏资产。
- **vLLM wheel**：本次使用的 `vllm-0.26.0+cu130` 是为本机 PyTorch/CUDA 和 Ada SM 8.9 构建的 wheel；换 GPU 架构、CUDA 或 PyTorch 版本时需要重新构建或换用匹配的官方 wheel。
- **精确的上游模型 commit**：模型来源版本记录为 `master`，没有记录精确 commit。使用不同 revision 可能得到不同的数值。
- **闭环任务成功率**：没有测量。本文只评估固定上下文上的单步动作。

---

## 2. 前置条件

### 2.1 硬件

| 项目      | 要求 / 本次取值                                                       |
| --------- | --------------------------------------------------------------------- |
| GPU       | 单张 NVIDIA GPU，支持 BF16；本次为 RTX 4080，32\,760 MiB              |
| 显存      | V3 观测采样峰值 12.95 GiB；4B→1.7B 的 V3 为 19.47 GiB。建议 ≥24 GB    |
| CPU / RAM | 常规 x86_64；本次容器 RAM 充足，`gpu_metrics.csv` 记录了 CPU/RAM 采样 |
| 磁盘      | 模型约 1.5 GB + 3.8 GB + 7.6 GB；建议 ≥25 GB 可用空间                 |

### 2.2 操作系统与驱动

```text
Linux x86_64，内核 5.15.0-102-generic
NVIDIA 驱动 595.71.05（nvidia-smi 报告 CUDA 13.2）
CUDA Toolkit 13.0.88（PyTorch/vLLM 使用 cu130）
```

`nvidia-smi` 必须能正常输出 GPU 名称、显存和驱动版本；`torch.cuda.is_bf16_supported()` 必须为 `True`。

### 2.3 Python 与关键依赖

本次实际环境（以 `requirements.lock` 和各 run 的 `env.txt` 为准）：

| 包           | 版本                     |
| ------------ | ------------------------ |
| Python       | 3.12.3                   |
| PyTorch      | 2.12.1+cu130             |
| TRL          | 1.19.0                   |
| Transformers | 5.22.0                   |
| PEFT         | 0.22.0                   |
| Datasets     | 5.2.0                    |
| Accelerate   | 1.16.0                   |
| vLLM         | 0.26.0+cu130（本机构建） |
| Triton       | 3.7.1                    |
| pytest       | 9.2.0                    |

检查命令：

```bash
cd /path/to/AgentOPD-SystemOpt
source .venv/bin/activate
bash scripts/check_env.sh
python -m pip check
```

预期输出包含：

- `TRL API DistillationTrainer OK`
- `CUDA ... True BF16 True`
- `python -m pip check` 输出 `No broken requirements found.`（或等价的无冲突提示）

> **注意：** `requirements.lock` 是本次机器的 `pip freeze`，其中包含conda包和本机vLLM wheel的安装记录；原始绝对路径已替换为`/path/to/AgentOPD-SystemOpt`。该文件不能直接作为跨机器安装清单。若要新建环境，先阅读`scripts/setup.sh`，再根据目标机器的CUDA/GPU选择匹配的PyTorch、vLLM和TRL版本；安装完成后重新生成锁文件。`results/`中的绝对路径也已脱敏，重新运行时应按实际目录配置模型和数据路径。

### 2.4 vLLM wheel

本次使用的 wheel：

```text
.venv/build/vllm-0.26.0+cu130-cp312-cp312-linux_x86_64.whl
```

构建条件：

- 目标 GPU 架构：Ada SM 8.9（RTX 4080）；
- 使用本机 PyTorch 2.12.1+cu130 和 CUDA 13.0；
- 构建时跳过 Hopper 的 FlashAttention 3；
- 单卡、Tensor Parallel = 1。

在 Ampere/Ada 以外的 GPU 上，或 CUDA/PyTorch 版本不一致时，不能假设该 wheel 可用。此时应使用官方匹配 wheel，或按 vLLM 文档从源码构建，并重新跑 smoke 检查 `use_vllm=True` 路径。

### 2.5 模型

模型下载到 `model/` 目录，训练脚本直接读取本地目录：

```bash
python3 -m venv .modelscope-venv
.modelscope-venv/bin/python -m pip install modelscope
.modelscope-venv/bin/modelscope download \
  --model Qwen/Qwen3-0.6B --local_dir ./model/Qwen3-0.6B
.modelscope-venv/bin/modelscope download \
  --model Qwen/Qwen3-1.7B --local_dir ./model/Qwen3-1.7B
.modelscope-venv/bin/modelscope download \
  --model Qwen/Qwen3-4B --local_dir ./model/Qwen3-4B
```

每个目录必须包含 `config.json`、tokenizer 文件和完整权重。正式实验使用的学生/教师为 `model/Qwen3-0.6B` 和 `model/Qwen3-1.7B`；4B 只用于扩展实验和 4B→1.7B 质量评估。

设置环境变量：

```bash
export OPD_STUDENT_MODEL="$(pwd)/model/Qwen3-0.6B"
export OPD_TEACHER_MODEL="$(pwd)/model/Qwen3-1.7B"
export OPD_STUDENT_REVISION=master
export OPD_TEACHER_REVISION=master
```

`revision` 会记录到 `run_meta.json` 作为来源信息；使用本地目录时不会作为 Hugging Face revision 传给 `from_pretrained`。

### 2.6 数据

仓库已包含：

```text
data/turns.jsonl                           # 适配后的 716 条上下文
data/turns.manifest.json                   # 划分、长度等数据摘要
```

本仓库未包含原始专家轨迹、ALFWorld游戏资产或原采集环境。从头采集需要自行准备ALFWorld 0.4.2、TextWorld 1.8.0及游戏资产，并将获得的轨迹整理为`prepare_data.py`接受的JSONL格式。现有`data/turns.jsonl`可直接用于已保存结果的复核和重新训练。

然后适配数据：

```bash
python scripts/prepare_data.py \
  --input /path/to/alfworld_expert_rollouts.jsonl \
  --output data/turns.jsonl \
  --tokenizer "$OPD_STUDENT_MODEL" \
  --seed 42 \
  --max-prompt-tokens 1024
```

预期 `data/turns.manifest.json` 包含：

```json
{
  "counts": { "train": 661, "heldout": 55 },
  "episodes": 36,
  "prompt_tokens": { "min": 101, "max": 1023, "mean": 535.62 },
  "history_trimmed": 129
}
```

> `prepare_data.py` 会覆盖 `--output`。若要保留已有结果，先复制到备份路径。

---

## 3. 逐步复现

所有命令默认在项目根目录执行：

```bash
cd /path/to/AgentOPD-SystemOpt
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export OPD_STUDENT_MODEL="$(pwd)/model/Qwen3-0.6B"
export OPD_TEACHER_MODEL="$(pwd)/model/Qwen3-1.7B"
export OPD_STUDENT_REVISION=master
export OPD_TEACHER_REVISION=master
```

### 3.1 本地静态检查

```bash
python -m pytest -q
python -m compileall -q src scripts tests
for variant in v0 v1 v2 v3; do
  python scripts/train.py --variant "$variant" --check-config > /dev/null || exit 1
done
echo "四组配置均可解析"
```

预期：测试通过，编译无错误，四组配置均可解析。这一步不加载模型、不训练。

### 3.2 Smoke（3 步）

```bash
bash scripts/smoke.sh
find results -maxdepth 2 -name summary.json -print
```

`smoke.sh` 对 V0、V1、V2 各运行 3 步。检查最近的 V1：

```bash
SMOKE_V1=$(find results -maxdepth 1 -type d -name 'smoke_v1_*' | sort | tail -n 1)
python -m json.tool "$SMOKE_V1/summary.json"
tail -n 8 "$SMOKE_V1/steps.jsonl"
tail -n 5 "$SMOKE_V1/gpu_metrics.csv"
```

预期 `summary.json` 中：

- `"steps": 3`
- `"adapter_changed": true`
- V1 的 `"last_vllm_synced_step": 2`
- `loss` 为有限值，无 OOM/NaN

### 3.3 Pilot（10 步，1 次）

```bash
bash scripts/run_benchmark.sh \
  --variants v0,v1,v2,v3 --steps 10 --repeats 1 --warmup 3
python scripts/summarize.py --results results/
head -n 20 results/comparison.csv
```

每组实际训练 13 步（3 步 warmup + 10 步计时），`comparison.csv` 只统计后 10 步。检查四组都完成、`p50_step_s` 和 `gpu_sampled_peak_mib` 有值。pilot 的加速比不作为最终结果，只用于确认显存与时间可接受。

### 3.4 正式计时（50 步，3 次重复）

```bash
bash scripts/run_benchmark.sh \
  --variants v0,v1,v2,v3 --steps 50 --repeats 3 --warmup 3
```

这一步会生成 12 个目录，名称为：

```text
results/v0_r1_<UTC时间戳>  ...  results/v3_r3_<UTC时间戳>
```

每个 run：

- 全新进程；
- 3 个参与训练的 warmup 步；
- 50 个计时步；
- 保存 `config_resolved.yaml`、`run_meta.json`、`env.txt`、`stdout.log`、`steps.jsonl`、`gpu_metrics.csv`、`summary.json`。

> `train.py` 要求输出目录不存在；`run_benchmark.sh` 使用秒级 UTC 时间戳，正常不会冲突。若手工指定 `--output`，请使用新目录。

为了只汇总正式 run，建议把 12 个 `v*_r*` 目录集中到一个干净目录（本次对应 `results/formal_20261205T123755Z/`），再运行：

```bash
mkdir -p results/formal_repro
mv results/v0_r* results/v1_r* results/v2_r* results/v3_r* results/formal_repro/
python scripts/summarize.py --results results/formal_repro
```

也可以直接对 `results/` 汇总，但 `summarize.py` 会把 smoke、pilot 和正式 run 都写进同一张 `comparison.csv`；此时分析正式结果必须筛选 `run` 名匹配 `v[0-3]_r[0-9]` 且 `steps == 50` 的行。

### 3.5 校验正式 run 数量与数据一致性

```bash
python - <<'PY'
import csv
from collections import Counter
from pathlib import Path
rows = list(csv.DictReader(Path('results/formal_repro/comparison.csv').open(newline='', encoding='utf-8')))
formal = [r for r in rows if r['run'].startswith(('v0_r','v1_r','v2_r','v3_r')) and r['steps'] == '50']
counts = Counter(r['variant'] for r in formal)
print('正式实验次数：', dict(counts))
assert counts == {'v0': 3, 'v1': 3, 'v2': 3, 'v3': 3}
print('12 次正式 run 完成')
PY
```

### 3.6 V0 阶段补测

使用正式实验冻结的数据和 V0 配置：

```bash
python scripts/profile_v0.py \
  --data results/formal_20261205T123755Z/input/turns.jsonl \
  --output results/profile_repro_$(date -u +%Y%m%dT%H%M%SZ) \
  --steps 20 --warmup 3
```

若没有`results/formal_.../input/turns.jsonl`，改用`data/turns.jsonl`。

预期生成：

```text
<output>/phase_steps.csv
<output>/phase_summary.txt
<output>/phase_summary.csv
```

阶段补测使用 CUDA 同步主机墙钟，同步会改变算子重叠并引入额外开销；它只用于归因，不替代正式端到端加速比。

### 3.7 留出集动作评估

#### 3.7.1 重放留出集标签（可选；仓库已包含）

仓库已包含`results/eval_20261205T132132Z/heldout_labeled.jsonl`。若要重新生成标签，需另行准备原始专家轨迹、ALFWorld游戏资产及对应依赖；只有本仓库文件时无法执行下列步骤：

```bash
mkdir -p results/eval_repro
python scripts/prepare_action_eval.py \
  --raw /path/to/alfworld_expert_rollouts.jsonl \
  --prepared data/turns.jsonl \
  --games /path/to/alfworld/json_2.1.1/train \
  --output results/eval_repro/heldout_labeled.jsonl
```

预期最后一行：`Replayed 55 heldout decisions across 4 solved episodes.`

#### 3.7.2 训练用于评估的 adapter

```bash
for variant in v0 v1 v2 v3; do
  python scripts/train.py --variant "$variant" \
    --steps 50 --warmup 3 \
    --data results/formal_20261205T123755Z/input/turns.jsonl \
    --output "results/eval_repro/fit_$variant" --save-adapter
done
```

每组 53 次优化器更新，与正式计时配置相同。正式计时 run 没有保存 checkpoint；这里的 adapter 是另跑的，因此质量评估是“相同配置、相同数据、相同 seed”的证据，不是计时 run 同一组权重的严格对照。

#### 3.7.3 评估

```bash
python scripts/eval_actions.py \
  --eval-data results/eval_repro/heldout_labeled.jsonl \
  --student "$OPD_STUDENT_MODEL" \
  --teacher "$OPD_TEACHER_MODEL" \
  --v0-adapter results/eval_repro/fit_v0/adapter \
  --v3-adapter results/eval_repro/fit_v3/adapter \
  --adapter student_v1=results/eval_repro/fit_v1/adapter \
  --adapter student_v2=results/eval_repro/fit_v2/adapter \
  --output results/eval_repro/scores
```

输出目录必须不存在；脚本会写入 `accuracy.csv`、`per_episode.csv`、`summary.txt` 和每个模型的预测 JSONL。

### 3.8 4B→1.7B 扩展

```bash
export OPD_STUDENT_MODEL="$(pwd)/model/Qwen3-1.7B"
export OPD_TEACHER_MODEL="$(pwd)/model/Qwen3-4B"

python scripts/train.py --variant v3 \
  --steps 50 --warmup 3 \
  --data results/formal_20261205T123755Z/input/turns.jsonl \
  --output results/scale_repro --save-adapter
```

预期在 RTX 4080 上单步中位耗时约 0.818 s，采样峰值显存约 19.47 GiB，训练墙钟约 44.5 s。换 GPU 或驱动后数值会变化，应重新记录。

---

## 4. 预期结果与验收标准

### 4.1 正式计时

以本次 RTX 4080 的结果为参考：

| 组别 | 生成引擎      | attention | 中位耗时 (s) | 三次范围 (s) | 相对 V0 | 采样峰值 (GiB) |
| ---- | ------------- | --------- | -----------: | -----------: | ------: | -------------: |
| V0   | TRL 原生生成  | eager     |        1.032 |  1.014–1.034 |   1.00× |           5.65 |
| V1   | colocate vLLM | eager     |        0.686 |  0.686–0.692 |   1.50× |          14.29 |
| V2   | TRL 原生生成  | SDPA      |        0.916 |  0.915–0.953 |   1.13× |           5.31 |
| V3   | colocate vLLM | SDPA      |        0.649 |  0.640–0.659 |   1.59× |          12.95 |

验收时建议检查：

- 12 个正式 run 全部有 `summary.json`；
- 每个 `summary.json` 的 `steps` 为 53、`warmup` 为 3、`adapter_changed` 为 `true`；
- V1/V3 的 `last_vllm_synced_step` 为 52；
- `comparison.csv` 中 `steps == 50` 的行恰好 12 条，每个 variant 3 条；
- V3 的中位耗时低于 V0，V1 低于 V0，V2 低于 V0；顺序和量级与上表一致；
- V1/V3 的采样峰值显存明显高于 V0，V2 略低于 V0。

由于 GPU 时钟、温度、驱动和模型 revision 可能不同，允许数值有百分之几到十几个百分点的偏差；但“V3 最快、V2 比 V0 略快且最省显存、vLLM 显著增加显存”这组定性结论应当稳定。

### 4.2 V0 阶段分解

参考值（3 步 warmup + 20 步计时，平均 1036.9 ms）：

| 阶段                   | 平均 ms |  占比 |
| ---------------------- | ------: | ----: |
| 学生模型生成           |   517.7 | 49.9% |
| 反向传播与检查点重计算 |   254.7 | 24.6% |
| 学生主干前向           |   113.7 | 11.0% |
| 教师主干前向           |    90.2 |  8.7% |
| 数据准备、梯度裁剪等   |    49.2 |  4.7% |
| AdamW 更新             |     7.1 |  0.7% |
| logit 投影与蒸馏损失   |     4.2 |  0.4% |

验收重点：生成占比约一半，反向是第二大项；若生成占比显著偏离，先检查模型、序列长度、batch size 和是否误用了 vLLM。

### 4.3 留出集动作评估

1.7B→0.6B：

| 配置              |       专家匹配 |      可执行动作 |
| ----------------- | -------------: | --------------: |
| 原始学生          |  1/55（1.82%） | 12/55（21.82%） |
| 教师              | 7/55（12.73%） | 14/55（25.45%） |
| V0 / V1 / V2 / V3 |  1/55（1.82%） | 12/55（21.82%） |

4B→1.7B：

| 配置     |       专家匹配 |      可执行动作 |
| -------- | -------------: | --------------: |
| 原始学生 | 7/55（12.73%） | 14/55（25.45%） |
| 教师     | 8/55（14.55%） | 21/55（38.18%） |
| V0       | 7/55（12.73%） | 15/55（27.27%） |
| V1       | 7/55（12.73%） | 14/55（25.45%） |
| V2       | 7/55（12.73%） | 15/55（27.27%） |
| V3       | 7/55（12.73%） | 16/55（29.09%） |

验收重点：专家匹配率不因优化而下降；可执行动作的 ±1–2 条差异只作为描述性结果，不能说明稳定提升。55 条、4 局、1 个 seed 的样本量不支持强统计推断。

---

## 5. 已有结果复核（不重新训练）

仓库已包含正式结果，可以直接从原始记录复核报告数字：

```bash
cd /path/to/AgentOPD-SystemOpt

# 正式汇总（12 个 run）
python scripts/summarize.py --results results/formal_20261205T123755Z

# 查看汇总表
cat results/formal_20261205T123755Z/comparison.csv
cat results/formal_20261205T123755Z/summary.txt
```

`summarize.py`会从每个run的`steps.jsonl`和`gpu_metrics.csv`重新计算中位数、p95、采样峰值等，不依赖手工填写的数字。本代码仓库不包含报告图片或绘图代码。

---

## 6. 数据与结果清单

| 文件                                       | 说明                                                               |
| ------------------------------------------ | ------------------------------------------------------------------ |
| `data/turns.jsonl`                         | 716条适配后的决策上下文                                            |
| `data/turns.manifest.json`                 | 记录 train 661 / heldout 55、36 局、prompt 101–1023、129 条裁剪    |
| `results/formal_20261205T123755Z/`         | 12 个正式run、`comparison.csv`、`summary.txt`、`requirements.lock` |
| `results/profile_v0_20261205T130706Z/`     | `phase_steps.csv`、`phase_summary.csv`、`phase_summary.txt`        |
| `results/eval_20261205T132132Z/`           | 1.7B→0.6B的留出集标签、预测与评分；adapter权重未包含               |
| `results/eval_factorial_20261205T140715Z/` | 两对模型 V0–V3 的准确率汇总与逐样本配对变化                        |
| `results/scale_4b1p7b_20261205T134015Z/`   | 4B→1.7B V0、V3的单步耗时、显存与评估摘要                           |

---

## 7. 已知限制与不可复现因素

1. **精确模型版本缺失**：`run_meta.json` 记录 `student_revision: master`、`teacher_revision: master`，没有精确 commit。不同下载时间可能得到不同权重。
2. **vLLM wheel 与硬件绑定**：本机 wheel 面向 Ada SM 8.9，构建时跳过 Hopper FA3。换 GPU/CUDA/PyTorch 后需要重新构建或换 wheel，性能与显存会变化。
3. **单机、单卡、单 seed**：正式计时每组 3 次重复，留出集 1 个训练 seed、4 局上下文。结果描述的是本机本配置，不是跨平台保证。
4. **显存是采样峰值**：`gpu_metrics.csv` 每 1 s 采样一次，峰值可能低于真实瞬时峰值；vLLM 的 KV cache 分配可能只在采样中体现。
5. **阶段计时有同步开销**：`profile_v0.py` 在每个边界调用 `torch.cuda.synchronize()`，会改变算子重叠并引入额外开销；阶段占比用于归因，不替代正式端到端结果。
6. **质量评估与正式计时分离**：1.7B→0.6B正式计时没有保存checkpoint，评估adapter按相同配置另跑；4B→1.7B探索性运行保存了adapter，但每组仅运行一次。
7. **未做形式化验证**：本文使用运行时断言、单元测试和不变量检查，未对训练管线做形式化建模或证明。
8. **未在全新机器从零重演**：现有环境已在本机通过检查，但完整的“新机器 → 安装 → 下载 → 采集 → 训练”流程尚未做端到端重演。首次在新机器复现时，建议先跑 `smoke.sh` 和 10 步 pilot，再跑正式 12 次。

---

## 8. 提交材料清单

| 材料       | 位置                                                                                                                                                             |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 研究报告   | 单独提交，未包含在本代码仓库中                                                                                                                                   |
| 复现声明   | `README.md`（本文件）                                                                                                                                            |
| 源代码     | `src/`、`scripts/`                                                                                                                                               |
| 配置       | `configs/base.yaml`、`configs/v0.yaml`–`v3.yaml`、`configs/smoke.yaml`                                                                                           |
| 环境与版本 | `requirements.lock`、正式计时run的`env.txt`、各run的`run_meta.json`                                                                                              |
| 中间数据   | `data/turns.jsonl`、`data/turns.manifest.json`、`results/eval_20261205T132132Z/heldout_labeled.jsonl`                                                            |
| 结果数据   | `results/formal_20261205T123755Z/`、`results/profile_v0_20261205T130706Z/`、`results/eval_factorial_20261205T140715Z/`、`results/scale_4b1p7b_20261205T134015Z/` |
| 自动化入口 | `scripts/run_benchmark.sh`、`scripts/summarize.py`                                                                                                               |

---

## 9. AI 辅助声明

本项目使用Claude和Codex辅助需求梳理、脚本调试及文稿编辑。实验数据由ALFWorld专家轨迹回放和项目脚本在真实GPU上产生，AI未生成或修改实验数据；报告数值可由`results/`复核。实验设计与结果解释由作者负责。
