# LLM · 从随机初始化到等能力成本验收

适配目标为 Ryzen 7 5700X、DDR4 64 GB、RTX 3090 24 GB。参考训练器使用 PyTorch、GQA、RoPE、SwiGLU、RMSNorm、AdamW 与可选 FSDP2。启动模型不加载预训练权重。

## [分词器资料与公开基准](TOKENIZER-BASELINES.zh-CN.md)

七个公开分词器和现有 1,024 词表完成同原文开发集比较。中文最低用量来自 Qwen3.5，英文、Python、数学样本上最低来自 SuperBPE。仅比较切分，未训练 32K 版本。输入哈希、逐域数字、无损探针和复跑命令见报告。

## [纯权重 CM · 两轮对照、12 本外部书和研发成本](CM-GAIN.zh-CN.md)

按随机初始化跑了 40 次开发筛选、12 次首轮比较、2 次中断前的重复和 9 次追加验证。第一轮六项比较全部否决。第二轮只有预登记的次要对照通过。直接读末步权重时，两层对三层混合 Muon 的 39 项 PPL 检查均在上限内，估算运算量比为 **1.6732–1.9040×**，配对中位数 **1.7886×**。两项 EMA 主比较和末步权重对 AdamW 均未通过，禁止当作 3090 或正式模型的提速。

- `python audit.py` 重算全部结果，`python -m unittest -v cm_cross_tests cm_depth_tests cm_gain_tests cm_tail_tests` 运行离线反例。
- [冻结后的结果](evidence/cm-tail-summary.json)和[原始绝对分数](evidence/cm-tail/replay.json)可逐项核对。[新版 3090 启动及归档命令](CM-GAIN.zh-CN.md)覆盖两轮单卡实验。CPU 结果不计入 1B、7B 或 70B 的预算。
- [1B 优化器配对](cm_pair_train.py)与 [70B 的 TP 矩阵归属实验](cm_matrix.py)另列。双进程 Gloo 只证明缩比算子的测试结果。

## [上轮实验 · 10 本外部书、等检索对照、扩层与冷迁移](CM-TRANSFER.zh-CN.md)

本轮新增 18 次 CPU 训练。六本书相对三层裸模型，带检索两层系统含准备时间的配对中位比为 **3.28×**。双方共享检索后，种子 7312 只有 **1.187×**，未达到预设 1.20×。另四本书的扩层方案相对三层带检索模型为 **1.52×**，对固定两层模型的独立增量未过线。保留失败样本，未给正式模型计入加速。

- 标准库执行 `python audit.py` 和 `python -m unittest -v cm_cross_tests cm_depth_tests`。审计会确认两项失败仍可复算。
- GPU 脚本、安装、预检、两个独立实验及 ZIP 复核见[第 5 章](CM-TRANSFER.zh-CN.md)。硬件验收仍待 RTX 3090 日志。
- [原生 Gloo 双进程结果](evidence/cm-ep-gloo-ci.json) 已由 Linux CI 实测。[扩层和恢复](evidence/cm-transition.json) 在缩比图上验证了 3→10 份模型文件的重分片。70B 只核对结构、分片映射及成本。

## [历史基线 · CM V2 与 70B 条件计算方案](CM-ADVANCED.zh-CN.md)

前一轮完成 24 次独立的 CPU 小模型训练。所有计时只覆盖同一本英文书的预测实验。正式训练预算仍按 **1.00×** 计算。

| 对照 | 结论 | 原始记录 |
|---|---|---|
| 同为 399,840 参数，V2 对 V1 | 达到 PPL 35 的配对墙钟时间比中位数 1.35× | [四组消融](evidence/cm-v2/) |
| 调过学习率的 816,000 参数 Dense 与带计数检索的 V2，两边均在 PPL 37 停止 | 3 对中有 2 对中段质量超限，整组否决 | [失败记录](evidence/cm-direct/) |
| 另取 3 个种子，Dense 仍为 37，V2 收紧至 35 | 两窗连续过线，中段也均合格。时间比中位数 4.46×，两边各加一次实测预处理成本后折算为 3.73× | [保守复核](evidence/cm-margin/) |
| 70B 结构与成本 | Dense 40→80 层，稀疏专家 24→48 层。复算 3,888 个单阶段与 216 个联合情景。10× 是探索目标，尚无实测 | [模型](cm_experts.py) · [联合核算](cm_joint.py) · [证据审核](cm_guard.py) |

上述倍率不能连乘。单卡新实验按[复跑命令](CM-ADVANCED.zh-CN.md)依次执行 cm_trial.py、cm_direct.py、cm_margin.py。稀疏模型实测仅限缩比图和 CPU 反例，70B 全尺寸只做无存储结构校验与推算，按范围排除实机验收。

**当前验收范围**　Linux CPU FP32 夹具已跑通。CUDA、NCCL、真实 FSDP2、多机、正式语料、GPU 显存和正式模型能力均未通过验收。旧版 1B 做过随机参数 CPU 前向，优化器更新 0 次。7B 和 70B 未做完整训练。

### 两个 CPU 进程的路由对照

运行 `python cm_ep_check.py --backend files` 复核 Top‑2、Top‑4 的不等批量、零接收端、共享梯度、专家梯度、AdamW 状态与路由偏置。[第一次](evidence/cm-ep-1.json) 与 [第二次](evidence/cm-ep-2.json) 除进程号外完全一致。这是缩比的本地文件传输正确性测试。原生 Gloo 在最初的本地环境初始化时[失败](evidence/cm-ep-gloo.log)，可用 `python cm_ep_check.py --backend gloo` 单独复测。后续 Linux CI 的 Gloo 成功记录单独保存。

## 复查全部证据

在仓库根目录用 Python 3.12 执行。此命令只需标准库，不下载模型、数据或依赖。

```bash
python audit.py
```

下表记录第一轮基线，保留原口径。

| 检查 | 读数 | 复核位置 |
|---|---|---|
| 两次 1,000 步，816,000 参数 | 首 20 步 6.705182，第 81–100 步 4.768424，末 100 步相对差 0 | [逐步记录](evidence/traces/)、[结果](evidence/checks.json) |
| 断点与恢复 | 101–200 步 loss 一致，121 个张量一致 | [恢复脚本](verify.py)、[故障注入](evidence/fault.stdout) |
| HF 双向转换 | 30 个权重完全相等，最大 logits 误差 1.91e-6 | [转换实测](evidence/bridge.log) |
| 旧版 CM 探索复核 | 同一英文书两个窗口，PPL ≤37 连续两次，三新种子串行时间比中位 4.51× | [逐次证据](evidence/serial/)、[复核程序](confirm.py) |

旧版 CM 结合较窄较浅的模型与固定训练集三元计数，仅用于 teacher-forced 评分。阈值 37 在首次观察后选定。计入同一语料预处理后中位比约 3.73×。不代表裸模型、生成吞吐、1B 训练或通用智能的收益。未将此倍数用于正式预算。

## Windows PowerShell 单卡验收

项目根目录执行。使用独立虚拟环境，无需激活脚本。Python 3.12、可运行 CUDA 12.6 wheel 的驱动与可访问 Project Gutenberg 的网络是前提。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe local.py --device cuda --out acceptance
```

最后一条会读取或下载 books.json 锁定的 9 个文本输入、校验 SHA-256、自训 BPE，运行两次 1,000 步，另起进程从第 100 步恢复，再验算。CUDA 不可用会明确退出。更换输出目录可再次运行。若下载版本变化，请将对应原版本放入 raw/，文件名为书号加 .txt。不得跳过散列后仍引用原实测。

## 旧版 3090 配对复测

先用上面的命令准备好 data。下列命令做三组串行对照，记录每对 GPU 的设备名、Torch 版本、显存高水位、建表、评分及墙钟时间。未达到两窗 PPL 门槛的组合不汇总倍数。该 CUDA 路径尚无本机读数。

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
.\.venv\Scripts\python.exe device_cm.py --device cuda --out cm-3090
Get-Content .\cm-3090\summary.json
```

## Linux CPU 复跑

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python local.py --device cpu --out acceptance
python tests.py
python pack_test.py
python budget.py
```

## 实验与安全

[中文评审稿](PRETRAINING.zh-CN.md) 给出正式配置、预算、威胁与发布审查、复现和自检。原始证据读数在 evidence/，若要重跑同名实验请用单独工作副本，以免覆盖原始证据。书籍正文、语料、模型权重、索引、任何密钥均不纳入仓库。对外发布需独立审查。请勿在主力设备直接启动完整 100B 任务。

[32K 自训分词器与压缩实验](TOKENIZER-32K.zh-CN.md) · 训练、保留集、压缩总成本、等 token 预算下的同文预测对照。未授予训练 CM。

[动态字节分块与自适应输出头](BYTE4.zh-CN.md) · 逐域 BPB、因果性验证、计算口径与实验重放。

[第五轮输出头与动态路由](FIVE.zh-CN.md) · 同先验对照、动态路由、因果残差及逐域复核。

[第六轮算子融合与上下文混合](SIX.zh-CN.md) · 分离局部耗时、成对完整训练步、分领域预测成本。
