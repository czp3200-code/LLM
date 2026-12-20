# 端到端 LLM 预训练技术栈

**评审版 · 2026-12-20**　从模型架构、训练算法、系统优化到训练器实现。目标设备为 Ryzen 7 5700X、DDR4 64 GB、RTX 3090。

[启动与复核](README.md) · [原始证据](evidence/) · [源码锚点](evidence/anchors.json) · [完整性清单](SHA256SUMS)

# 0　交付结论与默认假设

**裁定为单节点 CPU 复现通过，RTX 3090 及集群尚未完成验收。** 本包能从随机权重启动，包含自训分词器、训练、回滚、权重互转、逐步日志及可复算实验。先在 5700X 电脑运行第 7 章的短验收，再决定是否启动 1B 试跑。按第 8 章的成本模型，把 100B token 全压在这张卡上会占用约 472 个净训练日。即使小实验的 CM 成立，正式预算仍按 1.00× 编列。

| 问题 | 本次可复核的答案 | 证据边界 |
|---|---|---|
| 从随机模型启动了吗 | 816,000 参数，2,048 token/更新，两次各 1,000 步，首 20 步与第 81–100 步 NLL 均值的比值为 0.711155（后除前） | Linux EPYC 9V74，2 个 PyTorch 线程，FP32。第 9 章为小型验收模型，**不代表正式方案** |
| CM 到底降低了什么 | 同一留出书首尾两个窗口均达 PPL 37，重跑三种子，紧凑模型加三元计数的串行墙钟比中位 4.51×，训练矩阵 FLOPs 估算比中位 6.33× | 预处理后启动至判定并再评分一次。目标为探索后锁定，重跑种子独立，书籍未换。计数表参与推断 |
| 哪个环节实测失败 | Gloo 进程组创建报 Operation not permitted。没有可见 CUDA。CPU 速度预测有一次越界 | 见 evidence/local.stdout、tests.log、checks.json。未将单进程测试升级成 FSDP2 证据 |
| 怎么复查 | 从工程根目录执行 `python audit.py`，用 `python verify.py runs/A --repeat runs/B --resume runs/R` 复查自己重跑的实验 | 包内 evidence 保存已有实测。原始书籍由哈希清单重新取得，未打包全文。第 12 章列所有缺口 |

资料检索截止 **2026-12-20（北京时间）**。本轮实时检索了论文原文、官方硬件规格、框架文档、GitHub 固定标签和安装版本。模型内置知识的精确截止日期没有可核验值，本文以实查资料日期为边界。未租用 GPU，未接入用户电脑，未取得正式语料授权账本或生产评测套件。时间采用进程单调时钟，文件时间不证明第三方预注册。

**读数规则**　〔公〕指第 2 章可定位的公开事实。〔测〕指本包原始运行记录或由其直接计算的指标。〔算〕指公式或静态配置可重算的数值。〔设〕指作者工程决策。〔待〕指待上机检验的假设。表中未逐格标注的默认值、阈值和切换策略统一为〔设〕。执行目标按编号回到本章、第 8、9、10 章的「目标值／实测后回填／验收方法」列。配置输入、公式常数、作者论文报告值与实测值各自保留原单位，不作为项目达标声明。空栏 ___ 表示未取得实测数据。

## 高影响未知与停止条件

| 假设与默认值 | 影响及依据 | 若错，三处失效 | 最小实验与验证成本〔算／设〕 | 切换触发 | 状态 |
|---|---|---|---|---|---|
| U1　5700X、DDR4 64 GB、单 RTX 3090 24 GB。Windows 11 或 Linux，Python 3.12，CUDA 12.6 wheel | 用户硬件口径，H1/H2。显存与主存不能相加 | BF16 路径、micro=1 余量、保存时主存 | 启动查询，1B 试跑 10 步净约 134 s，另计启动与落盘 | BF16 不可用则中止该配置。余量不足走 M1 | 硬件由用户指定，驱动、温度与可用显存〔待〕 |
| U2　3090 持续 MFU 0.20，整机插座 450 W，电价 0.60 元/kWh | H1 给峰值，利用率、功耗和电价是情景输入 | 交期、电量、试验排队 | 试跑 100 步净约 0.37 GPU-h，记录电表与温度 | 低于 P1 下限则重新定价，先查内核与限频 | 〔待〕 |
| U3　有可撤回和可审计的 100B / 1T 训练 token，预先混好、跨集合去重 | 用户未提供。按 V=65,536 固定 token 预算 | 样本覆盖、PPL 比较、发布权 | 先做 10⁶ 文档清洗，预算 8 CPU-h，加 2 人时抽检。按留存率重算 | 授权缺失或污染即隔离，删样后重训 tokenizer 并重算进度 | 〔待〕 |
| U4　8 卡节点、独立高速互联，1B/7B/70B 的 MFU 分别 0.30/0.18/0.35 | H3、S2/S3 支持建模，具体互联尚无实测 | FSDP 暴露时间、PP 气泡、GPU-h | 各跑 100 更新，净预算约 0.61 / 14.30 / 144.75 GPU-h | P2 失守则先比节点内分片与跨节点复制，重测网络再扩容 | 〔待〕 |
| U5　CM 的等能力标准可由留出集 NLL 表示，检索服务能保留索引 | 仅适用于当前预测任务，C1/C2 提供动机 | 知识推理外推、服务成本、删除传播 | 先做第 9 章三种子，然后在不相交中英测试集做 1B 双臂各 10⁸ token ×3。按本地基线约 68 GPU-h，另计检索 | 一项能力退化越界、索引不能授权或全成本不足 2×，不得抵扣预算 | 局部〔测〕，外推〔待〕 |
| U6　共享 POSIX 文件系统，写后可见、单作业独占目录、吞吐 2 GB/s | 断点依赖分片完整与提交标记。吞吐为估值 | 恢复时长、保存频度、可见性 | 写读一代 1B 约 24.6 GB，理论下限约 12.3 s；强杀一个写者 | 可见性失败即停用共享恢复，改分代对象与独立提交清单 | 单节点校验〔测〕，多节点〔待〕 |
| U7　公开数据、外部模型和检索索引均需独立审批，CM 按算力倍增器解释 | 用户新增硬约束。G1、G2 是风险框架 | 数据许可、权重开放、外部接口 | 每次候选发布留 1 个审查日，跑删除、记忆、滥用三组回归 | 任一高风险未关闭，外部发布冻结 | 〔待〕 |

## 验收编号与回填表（T15）

| 编号 | 目标值 | 实测后回填 | 验收方法 |
|---|---|---|---|
| M1 | 本机 1B 实际峰值留 ≥2 GiB 设备余量，主机可用 ≥8 GiB | ___ | 第 7 章同时采集进程峰值、驱动空闲和主机可用内存，覆盖首次 Adam 更新及保存 |
| M2 | 单节点 CPU T1 比值 ≤0.85，T3 末 100 步差 ≤1%，重启续训逐步差 0 | 0.711155、0%、0 | checks.json 与原始 JSONL，独立脚本重算 |
| M3 | 单 3090 同配置重复上述三项 | ___ | local.py，记录驱动和设备。若无法确定性执行则失败 |
| M4 | HF FP32 往返权重逐元素相等，logits atol=rtol=10⁻⁵ | 30 个张量相等，最大绝对差 1.91×10⁻⁶ | bridge.py verify，用真实 AutoModelForCausalLM |
| M5 | 混合 CM 的全成本时间比 ≥2，双方均在两个窗口连续两次达 PPL 37 | 3 个 CPU 种子全过，另加共同预处理时间后串行中位 3.73× | confirm.py 与第 9 章。限定这一工作负载 |
| M6 | 同一门槛迁往新语料与 3090 后时间比 ≥2，正式下游质量同时过 Q1 | ___ | 目标机同卡交替顺序跑独立种子，服务量与审查成本同列 |
| M7 | 1B / 7B / 70B 达到指定 token 数和 Q1 | ___ / ___ / ___ | 从有效更新数和全局批算 token，核对最终原生断点与保留集 |
| M8 | 100 步试跑无未处理非有限梯度、无超出阈值的恢复事件 | CPU 主运行 0 起，3090 ___ | 查 trace 的 skip、rollback、restored 及退出码，故障注入另计 |

# 1　目标、预算与不做项

**执行顺序**　先跑两次确定性验收，再用通过审查的正式数据做 1B 显存试跑。试跑通过后，才以有效训练 token 决定是否扩到 100B。交付的终点是能够随机初始化、更新权重、恢复训练、独立评估并导出可读权重。模型发布另受第 10 章约束。

| 档位 | 精确参数量 | 语料预算 | 设备与上下文 | 训练吞吐情景〔算〕 | 能力判据与交付 |
|---|---:|---:|---|---:|---|
| 验收夹具，非正式 | 816,000 | 2,048,000 token | 单 CPU 或单 3090，128 | CPU 运行 A 实测含评估与断点 17,172 token/s | M2–M4，训练器基本正确性 |
| 本机 1B 试跑 | 1,023,485,952 | 32,768,000 | 1×3090，2,048 | 2,453 token/s | M1、M8，显存及持续更新 |
| 最小可行 1B | 1,023,485,952 | 100,000,000,000 | 1×3090，2,048 或 8×H100 SXM，4,096 | 2,453 或 380,303 token/s | M7、Q1，中英文续写、基础代码与常识评测 |
| 扩展 7B | 7,013,142,528 | 1,000,000,000,000 | 64×H100 SXM，4,096 | 260,783 token/s | M7、Q1，保留集、领域与推理代理评测 |
| 参考 70B | 69,526,102,016 | 1,400,000,000,000 | 512×H100 SXM，4,096 | 412,124 token/s | 仅作资源与故障域设计，未交付该拓扑的运行时 |

〔设〕单卡正式档与集群档使用同一参数结构，序列长度、全局 batch 与学习率不同，必须分开报告。3090 的执行顺序为 M3 再到 M1。7B 用本方案的 FP32 参数、梯度和两份 Adam 矩共需 104.50 GiB，超过该主机的显存与可用 RAM 预算。把推理时的量化权重大小当训练容量会误判。第 8 章按有效矩阵工作量计算，没有把 CM 预支成卡时折扣。

## T13　排除范围

| 本轮不做 | 量化理由或风险 | 进入新分支的触发条件 |
|---|---|---|
| RL、DPO、指令微调 | 没有偏好数据和奖励审计。会改变 next-token 目标 | Q1 通过，独立标注与奖励评测就绪，另立数据及优化器版本 |
| 多模态、音频与视觉编码器 | 当前词表和损失只有单一 token 流 | 出现经许可的配对语料，先用一小批对齐测试证明文字基线不退化 |
| 超过 32k 的上下文及动态 RoPE 扩展 | 从 4k 到 32k，完整注意力矩阵元素数增至 64 倍 | 4k→8k→16k→32k 逐档通过长短双评测，再决定更长上下文 |
| 正式 MoE、MLA、循环共享层 | 三档均 Dense，EP=1。当前 HF 映射不能无损容纳这些结构 | 与强 Dense 对手按同一能力和总成本达 M6，再实现独立导出协议 |
| 默认 CPU/NVMe offload、FP8 和 4-bit 全参数训练 | PCIe 与主存带宽未测，动态范围会改变稳定性 | M1 优化后仍失败才做 offload 原型，出现硬件和数值对照后才启新精度 |
| 未经审查的网页、未许可的合成数据与推理时外网搜索 | 去重、权利和可重放性失控 | G1–G4 通过，索引冻结、可撤销、可重放 |
| 对外宣称通用能力倍增、同时叠乘宣传值 | 训练 FLOPs、步时与推理系统能力的分母不同 | 独立语料、相同设备、强基线、完整成本、真实联合运行均过 M6 |

# 2　可核验来源与 CM 筛选

**核验口径（T9）**　A 指固定版本官方代码。A〔测〕只覆盖列出的本地命令，通过发布 wheel 调用该版本的实现。A〔未实测〕代表读到源码但未在其目标硬件执行。B 指能定位公式、超参或数据表的原文。C 仅记录背景、规格或候选线索，不能以其宣传结论启用默认算法。数字引用均为对原表的转述。来源数按作品去重，硬件、风险框架、语料与下方候选线索不凑论文配额。

## 论文基线

| ID 与类别 | 可定位来源、等级 | 我核验的锚点与具体量 | 对应决策、冲突与裁决 | 未核验项／可信度 |
|---|---|---|---|---|
| A1 架构 | [Attention Is All You Need · 1706.03762](https://arxiv.org/pdf/1706.03762) B | §3.2.1–2，除以 √dₖ，原模型 8 个头、头维 64 | 保留缩放，因果 decoder 用 128 维头，放弃编码器 | 未复训翻译。公式高 |
| A2 架构 | [LLaMA: Open and Efficient Foundation Language Models · 2302.13971](https://arxiv.org/pdf/2302.13971) B | 表 2，6.7B 行 4096、32 层、32 头。§2.2–2.3，pre-norm、SwiGLU、RoPE、β₂=.95、裁剪 1.0、warmup 2,000 | 借用串联关系与优化器，词表、FFN、GQA、数据另算。7B 名称不保证参数相同 | 未复现原表任务分。配置高 |
| A3 架构 | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints · 2305.13245](https://arxiv.org/pdf/2305.13245) B | §2.2、表 1、§3.3，T5.1.1 XXL 的 GQA-8 与 MQA/MHA 对比 | 采用 K=4/8/8 分组。原作者做过 uptraining，本实现直接随机初始化 | 不能移植其解码耗时。原文高，迁移待测 |
| A4 架构 | [RoFormer: Enhanced Transformer with Rotary Position Embedding · 2104.09864](https://arxiv.org/pdf/2104.09864) B | §3.2–3.3，频率底数 10,000 和相对位置内积 | 用半维配对与 HF 一致，拒绝混用相邻维配对的旧权重 | 没做外推。公式高 |
| O1 算法 | [Decoupled Weight Decay Regularization · 1711.05101](https://arxiv.org/pdf/1711.05101) B | §2 算法 2 的 α=.001、β=(.9,.999)、ε=10⁻⁸ 与衰减分离 | 采用解耦。β₂ 依 A2 取 .95，按本项目步长调度，避免把 L2 混入矩 | 未复制图像任务。高 |
| O2 算法 | [Training Compute-Optimal Large Language Models · 2203.15556](https://arxiv.org/pdf/2203.15556) B | 表 3 的 Approach 1 给 1B 对应约 20.2B token，正文 70B 训练 1.4T | 用户的 100B、1T 是固定模型预算，不能标为 compute-optimal。保留早停对照 | 不重拟合所有幂律。原表高 |
| O3 算法 | [Deduplicating Training Data Makes Language Models Better · 2107.06499](https://arxiv.org/pdf/2107.06499) B | §4.1 连续 50 个 BPE token，§4.2 MinHash 候选再做编辑相似度 >.8 | 正式数据双层检查。夹具 13 词检查范围更窄，不能替代全文近重 | 未复制作者跨库清洗。高 |
| O4 算法 | [On the difficulty of training Recurrent Neural Networks · 1211.5063](https://arxiv.org/pdf/1211.5063) B | 算法 1，过阈值时整体按 τ/‖g‖ 缩放。τ=1 来自 A2 | 借用全局范数操作，自适应下界是本包设计 | 未移植 RNN 结论。公式高 |
| S1 系统 | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness · 2205.14135](https://arxiv.org/pdf/2205.14135) B | §3.1 算法 1，Bc=ceil(M/4d)，Br 受 d 和 SRAM 容量约束。§3.2 IO | 走 SDPA 后端分派，因果 mask 不显式建大矩阵。按 trace 判定是否融合 | 未测本卡 kernel。原算法高 |
| S2 系统 | [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models · 1910.02054](https://arxiv.org/pdf/1910.02054) B | §5.1–5.3、表 1，7.5B、DP64 全分片状态 1.88 GB，对照未分片 120 GB | 复算 16N/P 的状态下界，另列激活与临时 buffer。实现用 FSDP2 | 未把 ZeRO 引擎等同于 FSDP2。高 |
| S3 系统 | [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM · 2104.04473](https://arxiv.org/pdf/2104.04473) B | §2.2–2.3、图 4，1F1B，交错例每设备 2 个块。§3.2 节点内 TP | 70B 基线非交错，先扣实际气泡。相对理想开销与总时间占比分开 | 未复现集群吞吐。高 |
| S4 系统 | [PyTorch Distributed: Experiences on Accelerating Data Parallel Training · 2006.15704](https://arxiv.org/pdf/2006.15704) B | §3.2 算法 1，rank 0 广播，按参数逆序建 bucket，原文讨论 32 与 256 GPU | DDP 末 micro 才同步。不能把该 bucket API 当作 FSDP2 API | 未运行成功双进程。机制高 |
| C1 CM | [Reusing Pre-Training Data at Test Time is a Compute Multiplier · 2511.04234](https://arxiv.org/pdf/2511.04234) B | §3.2 检索每分片 top 100，表 2 在 MMLU 上由 sigmoid 反推等效计算，算术均值 4.86×、中位数 4.74× | 接受等能力比较方法。论文值不含本机索引与服务账，绝不挪用作本项目倍数 | 未跑其 RAG/MMLU。原表高，外推弱 |
| C2 CM | [Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens · 2401.17377](https://arxiv.org/pdf/2401.17377) B | §5.1、表 1，Llama-2 7B、Pile-train，Pile test PPL 5.83→5.06，区分稀疏与非稀疏插值 | 本包只借概率插值，改为固定 3-gram、固定权重 .5，公开两者差异 | 未复制后缀数组或 Llama-2。原表高 |

## 训练器、分片与互转实现

下表命令从包根执行，预先完成第 7 章的数据准备。F7–F10 从相应官方 tag 的仓库根目录、满足该仓库依赖后执行。GitHub 的路径、标签、blob SHA 与入口符号记录于 `evidence/anchors.json`。blob 是文件对象，不能当整仓提交。A〔测〕只断言被调用路径，未对整个上游仓库做构建认证。

| ID、等级与固定仓库 | 路径、已核验锚点 | 最小命令 → 预期片段 | 取舍、未核验范围与可信度 |
|---|---|---|---|
| F1 A〔测〕 [pytorch/pytorch v2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adamw.py) | torch/optim/adamw.py，AdamW，第 21 行。实装 git a1cb3cc05d46d198467bebbb6e8fba50a325d4e7 | `python train.py --out demo --until 100` → `"step": 100`，A.stdout | 正式默认 AdamW。CPU 高，CUDA 未验 |
| F2 A〔测〕 [huggingface/transformers v4.55.4](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/llama/modeling_llama.py) | src/transformers/models/llama/modeling_llama.py，408 行 LlamaForCausalLM | `python bridge.py verify --native demo/step0000100-at0000100 --hf hf --back back` → `"weights_equal": true`，需先做第 7 章 export/import | 选择标准 Llama 格式。CPU FP32 高，其他变体拒收 |
| F3 A〔测〕 [huggingface/tokenizers v0.21.4](https://github.com/huggingface/tokenizers/blob/v0.21.4/tokenizers/src/models/bpe/trainer.rs) | tokenizers/src/models/bpe/trainer.rs，182 行 BpeTrainer | `python prepare.py --out fresh` → `"vocab": 1024`，prepare.log | 自训 byte BPE。夹具高，正式 65,536 未训练 |
| F4 A〔测〕 [safetensors/safetensors v0.6.2](https://github.com/safetensors/safetensors/blob/v0.6.2/bindings/python/py_src/safetensors/torch.py) | bindings/python/py_src/safetensors/torch.py，321/355 行 save_file、load_file | `python tests.py` → `synthetic uneven shard merge (5, 3)`，另有恢复实测 | 只接受张量和独立 JSON。单机高，跨机原子性未验 |
| F5 A〔测〕 [pytorch/pytorch v2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/checkpoint.py) | torch/utils/checkpoint.py，343 行 checkpoint | `python tests.py` → `max grad error 1.4901161193847656e-08`，同 CPU | 非重入重算及分块交叉熵。小张量高，显存收益未验 |
| F6 A〔未实测〕 [pytorch/pytorch v2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py) | torch/distributed/fsdp/_fully_shard/_fully_shard.py，86 行；[2.8 文档](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html) 每参数按维 0 分片 | `torchrun --standalone --nproc-per-node=8 train.py --config cfg/1b.json --data prod --device cuda --out f6 --until 10` → run.json 的 `"kind": "fsdp2"` 及 finish | 默认多卡路径。仅验导入、源码与合成分片，整体验收低 |
| F7 A〔未实测〕 [deepspeedai/DeepSpeed v0.17.2](https://github.com/deepspeedai/DeepSpeed/blob/v0.17.2/deepspeed/launcher/runner.py) | deepspeed/launcher/runner.py，main、--num_gpus。[ZeRO 选项](https://deepspeed.readthedocs.io/en/stable/zero3.html) | `python -m deepspeed.launcher.runner --help` → `--num_gpus` | offload 备选。只读了入口，帮助输出也不能证明训练，低 |
| F8 A〔未实测〕 [NVIDIA/Megatron-LM core_v0.12.0](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.0/pretrain_gpt.py) | pretrain_gpt.py 和 megatron/training/arguments.py，解析 --num-layers | `python pretrain_gpt.py --help` → `--num-layers` | TP/PP 参考实现。未构建 CUDA 依赖，低 |
| F9 A〔未实测〕 [pytorch/torchtitan v0.1.0](https://github.com/pytorch/torchtitan/blob/v0.1.0/torchtitan/train.py) | torchtitan/train.py 的训练循环和 run_train.sh 的 debug_model.toml | `NGPU=1 bash run_train.sh --training.steps 2` → `Training completed` | FSDP2 工程对照。需配套数据与依赖，未运行，低 |
| F10 A〔未实测〕 [linkedin/Liger-Kernel v0.6.2](https://github.com/linkedin/Liger-Kernel/blob/v0.6.2/src/liger_kernel/ops/fused_linear_cross_entropy.py) | src/liger_kernel/ops/fused_linear_cross_entropy.py，已见类定义 | `python -c "from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction as F; print(F.__name__)"` → `LigerFusedLinearCrossEntropyFunction` | 备选，仅查符号。未装 Triton，数值和速度无证据 |

## CM 扩展检索与淘汰记录

以下 C 级资料只用于界定候选与排除条件。已核验列描述本次查到的范围，全部未重跑原作者的成绩。未确认算法、复现实验和成本三者一致前，收益统一按零入账。F6–F10 的系统对照与本表合并构成筛选全集。

| 候选与标识 | 等级与我核验的内容 | 裁决和重开条件 |
|---|---|---|
| [CoLA · 2502.10940](https://arxiv.org/pdf/2502.10940) | C，§3 低秩激活、分解投影与 CoLA-M 重算。核对机制，未复算其加速表 | 隔离测试。方阵 D→r→D 在 r=D/4 时矩阵乘约减半，额外激活与小 GEMM 可能抵消。固定真实墙钟、同 PPL 才能改结构 |
| [WildCat · microsoft/wildcat](https://github.com/microsoft/wildcat) | C，README 的 compress_kv、非因果推断和预先计算 KV 压缩 | 排除默认因果训练。只有可微分、无未来信息且带反向基准的版本才重开 |
| [SMELT · 2609.01343](https://arxiv.org/abs/2609.01343) | C，题名、摘要和论文页面指向计算匹配循环 MoE | Dense 无对应路由器。须记录重复执行层的真实 FLOPs、负载离散度和通信 |
| [LionMuon · 2609.35297](https://arxiv.org/abs/2609.35297) | C，摘要交替谱与符号方向。检索也出现同名 [2605.19811](https://arxiv.org/abs/2605.19811)，版本关系未确证 | 不拼合两份记录。须锁定唯一实现、矩阵参数和向量参数的更新及通信 |
| [TokenDrop · PMLR v306/kim26bc](https://proceedings.mlr.press/v306/kim26bc.html) 与 [同名 ACL 2023](https://aclanthology.org/2023.findings-emnlp.782/) | C，前者按 token 跳反向，后者处理 padding，均指向微调 | 夹具已密集 packing。排除跳梯度，除非从零训练等数据量证明长尾不退化；报告实际反传 token 数 |
| [DeMo · 2411.19870](https://arxiv.org/pdf/2411.19870) | C，解耦动量通信方向，未验证稀疏通信算子 | 单卡无梯度互联可省。多节点通信暴露超 P2 后才测，额外更新数计入 |
| [RoundPipe · 2604.27085](https://arxiv.org/pdf/2604.27085) | C，论文和题名针对多块消费级 GPU | 本机只有 1 卡，无跨卡流水。第二张卡到位且有 PCIe trace 后重开 |
| [FlowMoE · 2510.00207](https://arxiv.org/abs/2510.00207) | C，摘要为分布式 MoE 流水调度 | EP=1 无专家交换，需实证 EP 暴露瓶颈 |
| [SonicMoE · 2512.14080](https://arxiv.org/abs/2512.14080) | C，摘要的专家 IO 与 tile 优化，未验 3090 支持 | 先有 MoE 和硬件支持矩阵，再比较相同路由分布 |
| [X-MoE · 2508.13337](https://arxiv.org/pdf/2508.13337) | C，核对 HPC 专家调度问题域 | 仅保留为多节点 EP 对照，拒绝用 HPC 倍数估单卡 |
| [Muon is Scalable for LLM Training · 2502.16982](https://arxiv.org/pdf/2502.16982) | C，扩展检索。看了表 1 的更新 RMS 控制 | 下一轮优化器对手。用相同调参预算配 AdamW，矩阵正交化实耗和 RMS 都记账 |
| [Predictive Data Selection · 2503.00808](https://arxiv.org/abs/2503.00808) | C，扩展检索。摘要以预测能力做数据选择 | 只允许训练内代理集，选择器训练、淘汰文档和偏差一起计价 |
| [Cramming · 2212.14034](https://arxiv.org/abs/2212.14034) | C，扩展检索。单 GPU 固定时长训练 | 可借鉴墙钟评测；训练目标与本项目不同，不挪用结果 |

**结论**　真正进入实验的两项改动是减少层宽和深度、用训练集建立固定阶概率模型并在评分时插值。这两项有独立实现、联合臂和反例。单卡 GPU 与正式语料仍以无检索的 Dense 基线启动。CM 的完整验收在第 9 章，发布边界在第 10 章。

## 规格、隐私与复现参考

| ID | 公开锚点与核验边界 | 用法 |
|---|---|---|
| H1 C | [NVIDIA GA102 Whitepaper，附录 A 表 9](https://images.nvidia.cn/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf#page=44)，[3090 产品页](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/) | 规格级。3090 的 BF16、FP32 累加稠密峰值 71 TFLOP/s。142 为相应稀疏口径。24 GB、936 GB/s，未跑用户板卡 |
| H2 C | [AMD 5700X 规格](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-7-5700x.html) | 规格级，8 核 16 线程，64 GB 来自用户。内存频率、双通道未知 |
| H3 C | [NVIDIA H100 GPU，SXM Specifications](https://www.nvidia.com/en-us/data-center/h100/) | 规格级。BF16 1,979 TFLOP/s 带稀疏脚注，预算保守取稠密 989，HBM 3.35 TB/s，互联标称 900 GB/s |
| H4 C | [PyTorch 版本安装](https://pytorch.org/get-started/previous-versions/)、[随机性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)、[NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)、[Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) | 工具文档仅界定命令与限制，不保证跨平台比特一致或有加速 |
| G1 C | [NIST AI 600-1](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence) | 生成式 AI 风险背景。没有给本项目颁发合规证明 |
| G2 C | [NIST SP 800-122](https://www.nist.gov/publications/guide-protecting-confidentiality-personally-identifiable-information-pii) | PII 处理背景。项目的保留期和批准人需另行确定 |
| D1 C | [Project Gutenberg 第 12 号书](https://www.gutenberg.org/ebooks/12)，其余编号与 SHA-256 见 books.json | 文件来源与分割实测，未替任何地区裁定版权或分发资格 |

# 3　架构蓝图与自训词表

**一个模型族、一套张量命名。** 〔设，A1–A4、F2〕输入 `int64[B,T]` 经过 Embedding、L 个 pre-RMSNorm 残差块、最终 RMSNorm 和独立 LM head。Q/K 使用半维配对 RoPE，V 不旋转。无 bias、无 dropout、不共享词嵌入和输出矩阵。每次前向重新按位置 0…T−1 计算相位。训练不保存解码 KV 缓存。

| 结构 | L | D | 头 A / KV 头 K | 头维 H | FFN F | 词表 V | 输入+输出参数 | 注意力参数 | FFN 参数 | Norm 参数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 验收基线 | 3 | 128 | 4 / 2 | 32 | 352 | 1,024 | 262,144 | 147,456 | 405,504 | 896 |
| CM 紧凑臂 | 2 | 96 | 4 / 2 | 24 | 256 | 1,024 | 196,608 | 55,296 | 147,456 | 480 |
| 1B | 18 | 2,048 | 16 / 4 | 128 | 5,120 | 65,536 | 268,435,456 | 188,743,680 | 566,231,040 | 75,776 |
| 7B | 32 | 4,096 | 32 / 8 | 128 | 13,056 | 65,536 | 536,870,912 | 1,342,177,280 | 5,133,828,096 | 266,240 |
| 70B | 80 | 8,192 | 64 / 8 | 128 | 28,672 | 65,536 | 1,073,741,824 | 12,079,595,520 | 56,371,445,760 | 1,318,912 |

令 H=D/A，单层 Q、O 合计 2D²，K、V 合计 2DKH，三投影 SwiGLU 是 3DF，两个 RMS 增益 2D。故 **N=2VD+L(2D²+2DKH+3DF+2D)+D**。张量按 PyTorch Linear 的 [out,in] 存放。〔测〕budget.py 用 meta 张量逐参数计数，fit.py 额外真正构建了 1,023,485,952 参数，FP32 CPU 输入 [1,128] 合成 ID，NLL 11.427985，采样 RSS 4,396,421,120 B。优化器步数为 0，不能用于 T1 或显存结论。

### 关键选择的六要素

| 默认选择 | 量化理由〔算〕 | 替代 | 切换条件〔设〕 | 失败模式 | 验证指标 |
|---|---|---|---|---|---|
| GQA，显式复制 K/V 后调 SDPA | 相对同 D 的 MHA，1B 少 113,246,208 参数，7B 少 805,306,368。4,096 长单序列 BF16 逻辑 KV 从 576→144 MiB、2,048→512 MiB | MHA / 单头 MQA / MLA | MHA 在等成本 Q1 明显占优才改，MLA 需新导出与内核 | 复制 K/V 会回涨激活，省掉投影不保证节省训练时间 | 每层显存、kernel、验证 NLL。70B KV 为 1,280 MiB，对照 10,240 MiB |
| Dense SwiGLU | 1B FFN 每层 31,457,280 参数，始终激活。门控为 SiLU(Wg x)⊙Wu x | 等参 GELU / MoE | 固定活跃计算、统计路由负载和通信，过 M6 | 稀疏通信压倒节省，门控异常放大 | 逐层输出 RMS、梯度峰值、PPL、吞吐 |
| 标准 RoPE θ=10,000 | 无可训练位置表，4k 内不引入插值 | 线性缩放或新的上下文训练 | T13 长度升级通过才换 | 奇偶或半维配对错误让 logits 漂移 | M4、位置平移测试和远距检索正确率 |
| pre-RMSNorm ε=10⁻⁵ | 每层两组 D 个增益，FP32 求均方，初值 1 | LayerNorm | 同初始化下持续溢出并经消融证实归一化是原因 | BF16 平方和溢出、残差幅度漂移 | 均方、非有限计数、末端梯度 |
| 独立 Embedding、head | 1B 比共享多 VD=134,217,728 参数，按 16 B/参多 2 GiB 常驻；HF 和分片无别名 | 共享矩阵 | 1B 在 M1 仍 OOM 且共享消融过 Q1 | 保存两份同名共享权重、梯度重复计数 | 参数公式、往返状态一致、峰值 |
| 初始化 N(0,0.02²)，O 与 down 投影标准差除 √(2L) | 1B 后两种矩阵 σ≈0.00333；假设残差增量近独立，方差累加不随 2L 直接放大 | 逐层按 fan-in 或 μP | 宽度迁移失效、层 RMS 呈持续偏移时重做宽度扫描 | 输出层过冷或过热 | 初始化 NLL 与 ln V 的差、层 RMS，禁止凭单个 loss 定因 |
| 双语 ByteLevel BPE 65,536 | 256 字节符号+4 控制符，最多 65,276 次新增合并。1B 输入与输出占 N 约 26.2% | 32,768 或 49,152，SentencePiece byte fallback | 在同字节预算 PPL 不可比时，用 BPB、吞吐及词表显存联合决策 | 英文子词挤占中文、控制符污染 | 分域 bytes/token、BPB、未知率、双向解码、泄漏计数 |

## T6　从原始语料到输入 ID

1. 固定版本文件先验 SHA-256。夹具把 Gutenberg 12 全书留出，训练 ID 为 11、1342、1400、1661、2701、76、84、98。剔除书头书尾，NFKC、合并空白、段落长度至少 48 字符。此规范会改变代码缩进，**正式含代码数据必须保留缩进**，因此第 4 章正式混合默认只用自然语言和数学文本。代码任务仅作诊断。用独立的代码保真处理链验收后再改变占比。
2. 先建立验证集规范化整段散列及连续 13 个空白词的拒绝集。训练段与其重合则删除，随后只把 train.clean 喂给 BPE，min_frequency=2，最多前 2,000,000 段。正式输入先按域均匀交织，避免文件顺序偏置。中文不能靠空格检查，正式另做连续字符与 50 BPE 检查，见第 10 章。
3. token ID 固定为 0 pad、1 BOS、2 EOS、3 unk，4…259 构成完整 ByteLevel 初始字母表。任意有效 UTF-8 可逐字节编码，**这里用字节覆盖实现回退**，没有声称设置 SentencePiece 的 byte_fallback 开关。段首尾显式放入 1、2。英中、希腊字母、换行、emoji 已测往返。训练时禁止把文本中的控制符当普通内容。
4. 输出连续小端 uint32。每次读 T+1 个 token，最后一个只作为尾标签。跨段允许看到前段 EOS 和下段 BOS，计算所有目标的 loss，不用 padding。严格文档隔离若成为硬要求，须改为按段块对角 mask 并重新测内核。
5. 词表合并先比较 special、normalizer、预分词器、decoder 与根字节 ID。主词表优先，逐对追加父项已存在的未重复合并；裁剪只删尾部。新词表必须重新分词，**不能**拿旧 ID 直接继续训练。训练前可重做全库，权重已生成后必须另立版本并按 token 字符串迁移两张词表矩阵，新增行随机初始化，清除对应优化器矩。当前实现仅支持训练前更换。

```bash
python prepare.py --raw raw --out data
python vocab.py data/tokenizer.json --size 768 --out cut
python vocab.py cut/tokenizer.json data/tokenizer.json --size 1024 --out merged
python tests.py
```

〔测〕夹具得到 14,929 个训练段、859 个验证段，丢弃整段重复 15 条，13 词冲突删除 0 条。train.bin 有 1,941,721 个 ID，valid.bin 有 61,279 个 ID。两次重训五项文件哈希一致。结果不能证明没有语义近重。〔设〕正式 V=65,536 需另跑，词表不足请求大小即中断。词表截断示例 768 是工具测试，不用于 T1/T3。

## 规模与能力假设

〔算，O2〕按精确参数计算，三档约 97.7、142.6、20.1 token/参数。1B 与 7B 更多面向固定部署尺寸下的长训练。每 1%、10%、50%、100% token 比对固定验证快照。拟合 L(N,D)=E+A/N^α+B/D^β 需要多尺寸、多预算、独立留出点；此处只给模型族与采样法，未估计常数。没有用单一 816k 实验预测 7B 绝对 PPL。

# 4　目标函数、数据、优化器与异常恢复

令 B 为 micro batch，T 为长度，P 为数据并行组大小，G 为累积次数。一个更新预测 **U=B×T×P×G** 个位置。训练目标为 **L=−Σ log pθ(xᵢ₊₁ ∣ x₀…xᵢ)/U**，单位 nats/token。所有 micro 等长，每卡按 G 除局部平均损失，DP 再取均值。若改为变长或屏蔽 token，须先 all-reduce 有效标签数并按全局分母缩放，不能沿用等长均值。评估 PPL=exp(总负对数似然/有效位置数)。跨词表改用 BPB=总负对数似然/(ln2×同一规范化文本的 UTF-8 字节数)，特殊标记须统一是否计费。

## 数据入口与课程

| 入口 | 数据契约、混合与阶段 | 主要取舍 | 失败判据与证据 |
|---|---|---|---|
| CPU 与 cuda-check | 训练集 8 书，整书留出 1 本。训练 2.048M 目标，约 1.055 遍有效流 | 验收不依赖已有词表、权重或标签。保留自然段和真实词频 | 哈希漂移、错用验证训练 BPE、目标移位错误即失败 |
| 正式训练数据 | 人审通过的 zh、en、math、explain 四个互斥文件，按规范化 UTF-8 字节约 35% / 40% / 15% / 10% 交织，先排除验证来源 ID 和中文 32 字符冲突 | 单一混合贯穿全程，按域再报 token 份额，不把字节份额冒充 token 份额 | 缺源、用完、审批字段缺失时停止。必须完成 O3 和 G1 清洗，人工审查不能由一个字符串代替 |
| 教学与课程 | 0 到 warmup 末仅改变 LR，再按余弦衰减。不做中途难度重排 | 固定域混合与序列长度降低混杂，另以 10% 训练预算检验末段调混 | 验证集连续两次变差超过 Q1，暂停扩量，按域检查梯度和重复率 |
| 评估数据 | 在 tokenizer 训练之前冻结保留集。每域固定字节样本，独立最终盲测集不得进入训练、CM、调参或 prompt 模板生成 | 训练期间的 valid 能影响停止点，故不能兼作最终独立测试 | 任何同来源冲突都隔离，重新产生测试集和版本 |

正式输入目录为 `domains/{zh,en,math,explain,valid}.jsonl`。每行有 source_id、rights_id、review、text 四字段。review 必须为 approved，source_id 是可追溯的文档来源键，rights_id 指向真实许可记录。每域内部先按来源分层并固定顺序。mix.py 每次选“已写字节数/权重”最小的一域。〔测〕合成反例移除 8 行，缺审查字段被拒。脚本本身不具备签发权。正式语料未提供。以下命令的 500 MB 是预处理试片上限量级，到最后一条完整记录为止，不能用于 100B 声明。

```bash
python mix.py --test
python mix.py --input domains --out reviewed --bytes 500000000
python prepare.py --reviewed --raw reviewed --out prod --vocab 65536
python sparse.py --data prod
```

**容量边界**　prepare.py 的规范化摘要和验证短语集驻内存，单机只接受能容纳的分片。正式 100B/1T 需先按规范化摘要前缀外排、跨片归并和全局评测反连接，训练一次词表并冻结，按统一词表编码后按顺序拼接小端 uint32，再做整体哈希。不能逐片自训。第 7 章的 stream_pack.py 提供固定词表流式编码和评测重合拒绝，前置授权与全局 MinHash 候选归并仍是独立门禁。以 4 B/token 算，100B/1T 的扁平流约 400 GB/4 TB。正式跑的 token 数、不同 token 位置数与重复曝光分别记账，不允许拿几本书循环填预算。

## 更新规则与六要素

对裁剪后梯度 g，mₜ=β₁mₜ₋₁+(1−β₁)g，vₜ=β₂vₜ₋₁+(1−β₂)g²，帽值除以 1−βᵗ。更新 θ←(1−ηλ)θ−ηm̂/(√v̂+ε)。只衰减 ndim≥2 的矩阵，包含嵌入和 head。标量与向量不衰减。foreach=False、fused=False 便于控制峰值。LR 在更新 i≤W 时为 ηmax·i/W，随后为 ηmax·[0.1+0.45(1+cos(π(i−W)/(S−W)))]，再乘异常恢复系数。S 是完整运行步数，--until 只截停，从而允许公平比较重启。

| 配置 | B × T × P × G | U token/步 | 峰值 LR | W 步 | S 步 | 评估及保存间隔 |
|---|---|---:|---:|---:|---:|---:|
| CPU / cuda-check | 8×128×1×2 | 2,048 | 1.5×10⁻³ | 40 | 1,000 | 100 |
| 3090-pilot | 1×2,048×1×16 | 32,768 | 1×10⁻⁴ | 80 | 1,000 | 100 |
| 3090-1b | 1×2,048×1×128 | 262,144 | 3×10⁻⁴ | 2,000 | 381,470 | 100 |
| 1b | 2×4,096×8×16 | 1,048,576 | 4×10⁻⁴ | 1,000 | 95,368 | 500 |
| 7b | 1×4,096×64×8 | 2,097,152 | 3×10⁻⁴ | 2,000 | 476,838 | 500 |
| 70B 拟议 | 1×4,096×8×128 | 4,194,304 | 1.5×10⁻⁴ | 2,000 | 333,787 | 250 |

| 默认 | 定量理由 | 对手 | 切换阈值 | 失败形态 | 验证 |
|---|---|---|---|---|---|
| AdamW β=.9/.95，ε=10⁻⁸，WD=.1 | 二阶矩时间尺度约 20 步，原 Adam .999 约 1,000 步。A2、O1 | .98 二阶矩或受控 Muon | Q1 无退化且单位质量成本下降，先比三种子 | 二阶矩响应过快、衰减叠加 | update/weight RMS、末 PPL、同能力成本 |
| 全 batch 等长 packing | 每步精确 U，批量消融固定 token 预算 | 文档隔离、课程混合 | 域间串扰或对隐私边界有要求 | 不同长度平均有偏、相邻段泄漏 | 标签计数、跨文档评测、数据游标 |
| warmup+cosine，末值 10% | A2，W 对应绝对 token 可由 WU 得到 | WSD，固定 plateau 后退火 | 训练总预算需动态延长时另立配置 | 续训重置 LR，或 alpha 极小掩盖波动 | 每步 LR 与恢复后逐项比对 |
| 不做破坏文本的增广 | 自回归原文目标对词序敏感。所有对照共享相同的逐 epoch 置换、连续 packing、文档边界与语料 | 仅对经审核的等价改写做独立实验 | 低资源域且人审确认语义保持 | 引入事实错误、测试污染 | 分域验证及重复率。没有为 T1、T3 关掉已启用的策略 |
| 仅用预训练交叉熵 | 每个输入位置一个标签，独立验证无奖励信号 | SFT、偏好损失 | 发布审查后另建优化器与数据版本 | 评价基础模型时掺入后训练效果 | 出口为 HF 目录、分词器哈希和 base checkpoint ID |

## T7　异常状态机

〔设，O4、train.py 的 event 与 main〕令 h 为最近 50 个有效更新的 NLL。至少 20 项后，以 m=median(h)、MAD=median(∣h−m∣) 建立阈值 m+max(0.5,0.2m,8×1.4826×MAD)。非有限值或裁剪前全局范数 >100 立即报警。范数裁剪上限从 1 起，在历史足够后取 min(1,max(.25,2×历史范数中位数))。检测用未裁剪范数。同步后的每卡须作相同决定。

| 当前与触发 | 动作 | 持久化与恢复后约束 |
|---|---|---|
| NORMAL，正常 | 提交 Adam 更新，cursor 与 step 前进 | 只用有效观察更新历史 |
| 任一异常，最近 10 次中不足 3 次 | 清梯度，跳过所有 rank 的这组 micro。cursor 前进，step 不动。LR 系数下次减半，最低 .125 | 日志记录 cursor、loss、范数和系数。20 个好更新保持降档，随后每次 ×1.05 至 1 |
| 第 3 次异常 | 恢复最近可用的干净快照。保留已消费 cursor，保留降档系数，清异常短窗 | 重新开始的 step 可倒退。被废弃的更新计入成本，不能重复计入有效 token |
| 无干净断点，或已回滚 2 次后又触发 | 非零退出，禁止无界重试 | 查数据、AMP、通信与优化器状态。设备 OOM 或 collective 失败交调度器整组重启 |
| 误触发 | 按游标离线重放同批 FP32，与邻批和同域对照。有效难例独立存放，不能在线偷偷回灌 | 统计按域丢弃率。超过 Q3 即停止并重新校准阈值，保存新实验 ID |

〔测〕从 step 100 注入 cursor 102、104、106，记录 skip、skip、rollback，恢复到 step=100/cursor=106，最终 step=112。注入发生在归约后标量上，证明控制流可走通。另用有限高 loss、NaN 范数和超大范数测试。真实 CUDA 非有限传播、机间失联及进程在两次落盘间死亡均未演练。干净快照的自动选择只作用于同进程持有的 latest；手动 --resume 必须检查所选快照的 recent 和 cool，重启后进程内尚未落盘的跳过记录可能重放。

# 5　优化、显存、通信与故障域

## 5.1　单卡与分片路径

| 默认选择 | 量化理由 | 替代 | 切换条件 | 失败模式 | 验证指标 |
|---|---|---|---|---|---|
| 单卡普通 Module，多 CUDA 卡用 FSDP2，一层一组，最外层收嵌入与 head | FP32 训练状态 16N B。8 路和 64 路理想常驻量见第 8 章 | 小型多 CPU 用 DDP，节点间慢则 HSDP；需 offload 用 DeepSpeed | 分片通信暴露超 P2 时先 HSDP；必须显式 TP、PP 时换 Megatron Core | 过大根组、跨机 AG 拖慢、梯度不同步 | 每 rank 时间、AG/RS 暴露、分片后范数和单卡等价 |
| GPU BF16 autocast，FP32 参数主副本、归约、RMS 计算和 CE | BF16 张量 2 B，FP32 4 B。BF16 默认不启用 GradScaler | 诊断 FP32；FP16 另配 scaler 并保存 scaler 状态 | BF16 不支持就停 GPU 方案，诊断用独立配置 | 溢出、下溢、自动类型提升扩大激活 | 每层 finite、loss、grad、分配峰值和算子 dtype |
| 非重入 block checkpoint，CE 按 256/512 行重算 | 2,048×65,536 FP32 logits 一次 512 MiB，256 行为 64 MiB。牺牲额外前向 | 选择性重算、Liger fused linear CE | 有余量且 M1 通过才关部分重算。融合必须通过梯度对照和成本对照 | 错误重算、重复通信、临时 fp32 权重梯度仍大 | tests.py 中 CPU 分块与原始最大梯度差 1.49×10⁻⁸。GPU ___ |
| SDPA 自动选择，确定性 CUDA 检查强制 math | 训练 4k 密集注意力每头 16,777,216 个可能位置，IO 成本高 | 显式 Flash、原生 GQA kernel、非融合参考 | profiler 确认回退且 Q2 合格，再做单因素切换 | mask、stride、设备导致回退。显式 repeat_interleave 展开 KV | 后端名、有效 token/s、误差、峰值 |
| 固定组成员，整组故障恢复 | 一次只接受一个完整 generation，避免不同步数混用 | 支持重分片的 DCP 或自定义弹性恢复 | 节点经常丢失且跨世界大小恢复通过 T5 扩展测试 | 单 rank 超时，半代可见，反复重放坏批 | 通信超时、作业退出码、最后有效步、重放成本 |

**显存账本〔算〕**　常驻 FP32 参数 4N、梯度 4N、Adam 的 m/v 共 8N。单卡按 1B 算为 3.813+3.813+7.626≈15.251 GiB。没有额外计入一份独立的 FP32 master，因为参数本身就是 master。激活重算时仅各层边界粗下界 (L+1)BTD×元素字节。3090 取 4 B 约 0.297 GiB。还要并列计入当前层 Q/K/V 与门控中间张量、未分片权重、梯度暂存、logits、CUDA context 和分配器保留未用空间。torch.cuda.max_memory_allocated 与 max_memory_reserved 是不同高水位，相减不能当同一时刻的碎片。应在同一采样点记 allocated、reserved、inactive_split、驱动空闲。

### T4　OOM 分解与最小修复顺序

下表 P、G、O、A、C、F 仅在本表分别代表参数、梯度、优化器、激活、通信与碎片。1B 单卡 P/G/O 基数见上文。FSDP 理想基数按分片度除，峰值另加当前和预取组。C 在单卡为零，CUDA context 另列。每次只改变一项，再用同 token 数和 M1 复测。

| 触发点 | P / G / O | A / C / F 的区分 | 首个最小动作 | 下一步与失败判据 |
|---|---|---|---|---|
| 初始化或搬到设备 | 4N / 0 / 0，可能整模复制 | A≈0，C 为组初始化，F 由空进程对照 | 主机建模后逐层分片，优化器在分片后构造 | 单卡 7B 仅 FP32 参数约 26.13 GiB 已失败；转集群，禁止硬启 |
| 第一次 forward 中段 | P 常驻，G/O 首次未建 | A 随 BT、F、T² 变化，C 为 AG，查 F | micro 2→1 同时 G 累积翻倍，开重算 | micro=1 时改短上下文并另记版本；对照 SDPA 回退 |
| head / CE 或 eval | P 常驻，后续可有完整 G/O | A 含 FP32 logits 和 log-softmax，C 根组，F 大块 | CE 512→256→128，禁缓存整段预测 | 若根组 AG 主导，独立拆嵌入及 head，并重测多次调用的 hook |
| 反向峰值 | P+4N 梯度，第二步已有 8N O | A 激活重放与临时权重梯度，C 为 RS/预取 | 降预取深度、保持每 micro 分片归约 | 仍不足用全分片或 ZeRO-3。禁用累积 no_sync 储全梯度 |
| 第一次 opt.step | 4N / 4N / 新增 8N | A 通常下降，C 通常空闲，foreach 可建整组暂存 | 关闭 foreach/fused 后再量。当前已关闭 | 单卡仍不足先更换分片方案，CPU offload 先验主机容量和带宽 |
| 恢复与导出 | 可能再持有完整 P 与 O | A≈0，C 为收集整模，F 为长存临时块 | 按 rank 在 CPU 恢复，导出逐参数拼接 | 禁止全员聚整模。主机内存不够转离线分片节点 |
| TP/PP 特有 | P/G/O 乘本地层数再按切分除 | A 包含在途 micro，C 来自 collectives，F 来自不等长缓冲 | 重排 PP 端点层，先减在途窗口 | 只有测得 TP 通信 buffer 主导且重算 P/G/O 后能放下才降 TP。否则增加 TP 或 PP |
| 多步后随机失败 | P/G/O 稳定 | 查 A 是否被日志引用，C 是否未释放，F 需快照 | 固定形状、日志 detach、清掉滞留引用 | 确认 inactive_split 过高后独立测 allocator。empty_cache 不能释放活张量 |

## 5.2　T8 通信时间线与量法

〔设，F6/S3/S4〕同一层先 all-gather 参数，再前向，反向前重新 all-gather，梯度 reduce-scatter。双缓冲时前一层计算可掩盖下一组通信。下面是相对顺序，**没有填入虚构的 GPU 时间轴**。AG 为 all-gather，RS 为 reduce-scatter，AR 为 all-reduce。

| 相对窗口 | 计算流 | 参数流 | 梯度流 | TP / PP 流 |
|---|---|---|---|---|
| t0 | 等待首组 | AG₀ | 空闲 | PP 接收前级激活 |
| t1 | F₀ | AG₁ 预取 | 空闲 | TP 行并行输出 AR 后才可加残差 |
| t2 | F₁ 到最后一层 | 释放并按需续取 | 空闲 | PP 发送激活，可与另一 micro 的本地计算重叠 |
| t3 | Bᵢ，含重算 | 预取 i−1 | RSᵢ₊₁ | TP 反向归约，PP 接收梯度 |
| t4 | B₀，结束梯度计算 | 释放旧组 | RS₁、RS₀ 尾部 | PP 回传到前级 |
| t5 | 全局范数、裁剪、opt.step | 无悬挂读取 | 所有必要归约必须完成 | 最后一个 micro 后更新 |

**量化口径**　对于同 rank 的 CUDA kernel 区间全集，通信时间取 NCCL 区间并集 C，其他核取并集 K。重叠=|C|+|K|−|C∪K|，未掩盖通信占比=(|C|−重叠)/观察跨度。按 primitive 分开取并集后占比可能相加超过 100%。取同一批有效更新的最慢 rank 和各 rank 中位数。timeline.py 的跨度是首末 GPU 核之间，不能替代完整 step 墙钟。SendRecv 可能承载 A2A，AR 可能是 TP 也可能是 DP。没有 NCCL communicator 或进程组映射时必须标未知。

| 资源 | 目标值〔设，P2 的分项上限〕 | 实测后回填 | 验收方法 |
|---|---|---|---|
| 3090 单卡 | 跨卡 AG、RS、TP AR、PP SendRecv、EP A2A 均为结构性 0 | ___ | 1 进程 trace 查 NCCL 核，不能拿 CPU 空 trace 证明 |
| 1B/7B | 未掩盖 AG ≤15%、RS ≤10%，无 TP、PP、EP | AG ___，RS ___ | 按统一优先级分摊并发区间，核对单组 trace；另报通信并集 |
| 70B | TP AR 或 AG+RS 暴露 ≤12%，PP SendRecv ≤5%，DP 暴露 ≤8%，EP=1 | TP ___，PP ___，DP ___ | 同步 rank 时钟标记，按组映射，核对 NCCL 日志和 PP 气泡 |
| 所有多卡档 | 通信未掩盖并集 ≤25%，稳态最慢 rank 步时不超过中位数的 1.15 倍 | ___ | 首 20 步后采 100 更新，独立重复 3 次；短 trace 只做定位 |

```bash
python train.py --config cfg/cuda-check.json --device cuda --out trace-one --profile --until 12
python timeline.py trace-one/trace/*.json
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,COLL torchrun --standalone --nproc-per-node=8 train.py --config cfg/1b.json --device cuda --data prod --out trace-eight --profile --until 12
python timeline.py trace-eight/trace/*.json
nsys profile -t cuda,nvtx,osrt -o node0 torchrun --standalone --nproc-per-node=8 train.py --config cfg/1b.json --device cuda --data prod --out nsys-eight --until 12
nsys stats --report cuda_gpu_kern_sum node0.nsys-rep
```

〔测〕profiler 采用 wait=2、warmup=2、active=5，CPU 只产生 CPU 事件。timeline.py 合成区间单测通过，真实 CPU 输入返回 no GPU kernel events。生产长采样取消 --profile，独立用 Nsight 采样稳态区间；不要把长 trace 单次开销混进吞吐合同。

| 可调量 | 默认与对照 | 切换依据 | 风险与验收 |
|---|---|---|---|
| DDP bucket | 本包 DDP 沿用运行库默认。单独构造 bucket_cap_mb=16、25、50 对照 | 小包过多先增，尾部长先减 | 仅 DDP 生效。看启动次数、暴露与峰值 |
| FSDP2 分组 | 每块一组，外层两个矩阵为主。比较两块并组、分离根组 | 1B 每块 BF16 约 83.9 MB，7B 约 404.8 MB，过大先拆 | 无 DDP bucket 参数。聚合省启动但提高峰值 |
| 预取窗口 | 默认运行库调度，对照显式 0、1、2 组前瞻 | AG 等待长且容量允许才增 | 记录最大存活组数、尾延迟与 OOM |
| 累积边界 | 单卡每 micro 反向。DDP 首 G−1 次 no_sync。FSDP2 每次 RS | FSDP2 若延迟归约必须先算未分片梯度 4N | 未缩放或二次平均可改变梯度。与小张量单卡对照 |
| 容错调度 | 全局唯一输出代，任何 rank 退出整组终止 | 丢节点时重建相同拓扑再恢复 | 先核验断点哈希和配置，禁止悄悄缩小 world |

## 5.3　T10 参考拓扑与带宽

**Dense 70B 采用 TP8 × PP8 × EP1 × DP8 = 512 卡，共 64 节点，每节点 8 卡。** 令 d=0…7 表副本，p=0…7 表 stage，t=0…7 表张量分片。节点号 8d+p，rank=64d+8p+t。下图按列给出流水路径，每个单元代表一个 8 卡节点。横向 PP 只连接相邻 stage 的同 t，纵向 DP 固定 p,t。每个节点内的 8 路 TP 同属一个 NVSwitch 域。

| 副本组 | P0 | P1 | P2 | P3 | P4 | P5 | P6 | P7 |
|---|---|---|---|---|---|---|---|---|
| D0 | N00 | N01 | N02 | N03 | N04 | N05 | N06 | N07 |
| D1 | N08 | N09 | N10 | N11 | N12 | N13 | N14 | N15 |
| D2 | N16 | N17 | N18 | N19 | N20 | N21 | N22 | N23 |
| D3 | N24 | N25 | N26 | N27 | N28 | N29 | N30 | N31 |
| D4 | N32 | N33 | N34 | N35 | N36 | N37 | N38 | N39 |
| D5 | N40 | N41 | N42 | N43 | N44 | N45 | N46 | N47 |
| D6 | N48 | N49 | N50 | N51 | N52 | N53 | N54 | N55 |
| D7 | N56 | N57 | N58 | N59 | N60 | N61 | N62 | N63 |

| stage p | 本地 block（从 0 编号） | 附加任务 | 节点与故障域 |
|---|---|---|---|
| 0 | 0–9 | 词表并行 embedding，输入 ID 与位置 | 0、8、16、24、32、40、48、56 |
| 1 | 10–19 | 前传激活，反传梯度 | 1、9、17、25、33、41、49、57 |
| 2 | 20–29 | 1F1B | 2、10、18、26、34、42、50、58 |
| 3 | 30–39 | 1F1B | 3、11、19、27、35、43、51、59 |
| 4 | 40–49 | 1F1B | 4、12、20、28、36、44、52、60 |
| 5 | 50–59 | 1F1B | 5、13、21、29、37、45、53、61 |
| 6 | 60–69 | 1F1B | 6、14、22、30、38、46、54、62 |
| 7 | 70–79 | final RMS、词表并行 head 与 CE | 7、15、23、31、39、47、55、63 |

每卡 8 个 Q 头、1 个 KV 头，FFN 列切 3,584。输入投影列并行，输出、down 投影行并行。基线不启 sequence parallel，PP 发送完整本地隐藏表示。每副本 128 个 micro，气泡占全部流水时间 (8−1)/(128+7)=5.19%，相对理想工作量的开销为 7/128=5.47%。这忽略端点负载不均。参考方案使用 DP 内分布式优化器，若仅分片主权重和矩，状态会高于第 8 章全分片下界，不能用下界直接配卡。

| 路径 | 有效载荷与带宽假设〔算／设〕 | 瓶颈与裁决 |
|---|---|---|
| TP 节点内 | BT×D×2=64 MiB。按每层正反向合计 4 次 AR、8 路 ring 系数 1.75、10 层、128 micro，每卡发送约 560 GiB/更新 | 假设有效单向 450 GB/s，链路忙时下限约 1.34 s，不等于未掩盖时间。若迟滞试 sequence parallel |
| PP 节点间 | 每相邻同 t 连接每方向 128×64 MiB=8 GiB/更新，激活前传、梯度回传 | 400 Gb/s 链路假设 80% 有效即 40 GB/s，单方向下限 0.215 s；8 路共享一条需乘竞争系数 |
| DP 节点间 | 按平均 N/64 片，8 路，各一次 FP32 梯度 RS 与 BF16 参数 AG，合计约 5.70 GB/卡/更新 | 每卡独享有效 40 GB/s 时约 0.143 s，需与 PP 同时测。嵌入与 head 使端点更高 |
| EP 默认 | EP1，实际算法上 0 个跨专家 A2A，0 B/更新 | 不捏造 MoE 吞吐。Dense 无路由，此项是结构值 |
| EP 反事实压力测试 | 若改 8 路专家，以每发送者 4,096 个不同 token、top-2、BF16 全宽、均匀路由，每次发 4,096×2×8,192×2×7/8=112 MiB。dispatch、combine 及反向共 448 MiB/专家层/micro | 假定每 stage 10 层全改、128 micro，即 560 GiB/更新。40 GB/s 下限 15.03 s，已高于预算步时。固定 512 卡需重分 DP 与 EP，重新定义数据批，拒绝直接启用 |

故障域从单卡扩展到整 TP 节点、PP 副本、依赖该副本的全体 DP。任一 rank 失效时停止全作业，隔离故障节点，验证最后完整清单，原拓扑替换后重启。没有在途 micro 的局部续跑证据。该拓扑是一份可核算的设计，随包的 train.py 仅支持单卡、CPU DDP 和一维 FSDP2。

# 6　训练器设计与恢复协议

**框架裁决**　默认多 GPU 实现用原生 PyTorch FSDP2（F6）。它保留每个参数名，维 0 分片与当前 HF 张量键的关系明确，1B 和 7B 不必加入 TP/PP 的第二套权重布局。单设备使用同一 LM 和训练循环，省去没有收益的进程组。若需 CPU/NVMe 卸载，转 DeepSpeed ZeRO-3 原型。若要执行 70B 的节点内 TP 和节点间 PP，转 Megatron Core。TorchTitan 作为 FSDP2 工程参照。三者的启动器和 checkpoint 不能混用。

```mermaid
flowchart TD
  A["授权记录与冻结评测集"] --> B["去重 · BPE · 打包"]
  B --> C["按 rank 切分样本"]
  D["随机种子与配置"] --> E["模型 · 分片 · AdamW"]
  E --> F["前向、反向与归约"]
  C --> F
  F --> G{"异常检测"}
  G -->|正常| H["裁剪与更新"]
  G -->|异常| I["跳批、降 LR 或恢复"]
  H --> J["验证与分片快照"]
  J --> K["HF 权重校验"]
  H --> C
  I --> C
  B --> L["只读计数表"]
  L --> M["独立 CM 评分"]
  J --> M
```

| 路径 | 接口及输入 | 返回与不可破坏的条件 |
|---|---|---|
| cfg/*.json、configs.py | 读 seed、结构、步数、预算、并行和精度。configs.py 用于重建主配置 | 入口核对实际 world 和 ceil(budget/U)，不允许恢复时修改调度 horizon |
| mix.py、prepare.py、stream_pack.py | 审查记录或锁定的书号 → 训练专用 tokenizer → 二进制流 | data/meta.json 绑定三份词表文件与两个 token 流的 SHA-256 |
| train.py 的 Stream | mmap 小端 uint32，不启用后台预取 worker | x,y 均为同设备 int64[B,T]。只读验证样本，不消费训练 cursor |
| model.py 的 LM.forward | x 与可选 y。Decoder 返回 [B,T,D] | 有标签直接返回标量 NLL，无标签返回 [B,T,V]。只在诊断和互转时取完整 logits |
| train.py 的 setup、build、schedule | torchrun 环境与 CPU/CUDA 选择，先分片再创建优化器 | 主参数 FP32，GPU BF16 受配置约束。没有隐式下载权重 |
| train.py 的 main、evaluate、event | 累积、归约、全局裁剪、状态机、提交、评估、保存 | 日志 trace.jsonl 含事件、更新、游标、LR、裁剪前范数、耗时、RSS 与设备高水位 |
| ckpt.py、bridge.py | 原生可恢复分片，单独提供 HF 权重互转 | schema=1，恢复时严格校验。权重导入清空 step 和矩，不冒充恢复 |
| cm.py、confirm.py、serial.py、sparse.py | 计数表、冻结窗口、早停、串行计时、稀疏 oracle | 检索证据和纯神经网络结果分开保存 |
| audit.py、tests.py、pack_test.py、verify.py | 已交付读数复算、结构测试、数据反例、训练结果比较 | 任一断言失败即非零退出。执行测试不要用 python -O |

## 6.1　数据顺序与日志契约

〔代码〕设 n=floor((token_count−1)/T)。第 e 遍选互素步长 a 与偏移 b，初始化种子为 seed+100003e，位置 (aj+b) mod n。每个 micro 的全局样本起点为 ((cursor×G+j)P+rank)B。验证顺序连续且彼此不重复。夹具每遍 15,169 个完整窗口，末尾不足一窗的目标丢弃。每个完整 epoch 内按互素置换无放回，单个全局批若跨 epoch，前后两侧可能有相同样本。仿射置换的随机性弱于全量洗牌，原文件若按域排序须先做分域交织。记录中 cursor 计消费批，step 计有效更新，遇回滚两者分离。

训练开始先验证 step 0，随后每 G 次 backward 只做一次 opt.step。DDP 的 no_sync 同时覆盖 forward 和 backward。单节点 dt 含读批、训练、裁剪及 CUDA 同步，不含评估和保存。wall 从首次评估后开始，含后续评估、保存及 --probe 额外快照。RSS 是离散采样最大值。卡上 allocated/reserved 是 PyTorch 进程高水位，外部进程与驱动需 monitor.py 采样。多卡当前训练日志由 rank 0 写出，未经全 rank MAX 汇总，不可当成正式集群吞吐。使用每 rank trace 交叉核实。

## 6.2　T5 二进制规范

| 文件 | 格式、字段与写入规则 | 读取失败判据 |
|---|---|---|
| r00000.safetensors 等 | 每 rank 一个二进制文件，model.参数名、adam.exp_avg.参数名、adam.exp_avg_sq.参数名、adam.step.参数名，另含 CPU 随机状态与可用时 CUDA 随机状态 | SHA-256 不符、缺键、模型形状或 dtype 不匹配即停。无不可信 pickle |
| r00000.json 等 | Python random、NumPy MT 状态、对应二进制摘要 | 摘要失败不使用该代 |
| index.json | schema、torch 构建号、kind、world、axis、catalog 全局形状/dtype、完整配置、数据哈希、step/cursor、历史、学习率降档和各文件哈希 | 版本、并行度、数据或配置不同即拒绝精确恢复 |
| COMMITTED | 所有 rank 先写临时文件、改名、barrier，rank 0 收集索引，最后写 index.json 的摘要作为提交标记 | 缺标记、标记错误、部分文件丢失即跳过该代。标记与清单一起被替换时不能防恶意篡改 |

FSDP2 的第 r 个分块取全局第一维按 ceil(rows/world) 划的连续区间，允许末块较短。DDP 每 rank 持有完整副本，导出只读一个。原生恢复只支持精确同版本、同布局。跨并行度采用第 7 章的**权重初始化**。如需保留 Adam 矩跨规模迁移，必须先实现同维拼接与重切、全局样本游标重映射及等价测试，本版本拒绝该模式。

**重启与失效**　恢复到新输出目录。首次完整更新后优化器状态齐备；从权重导入的 step 0 没有矩。CUDA 或系统崩溃时中止全部 rank，独立核对最新两代哈希，选完整且 recent 窗口清洁的一代。目录代号中同时记步与游标。保存未实现分布式事务、外部签名或对所有张量文件的断电持久化证明。仅靠改名不承诺掉电可恢复。跨信任域传输需在独立可信目录校验签名与摘要。

**存储限制**　参考实现保留每一代，不自动删除。1B 单代约 12.28 GB，试跑 1,000 步留十代即约 123 GB，加上主机临时空间与语料。正式单卡全程不轮换约 46.9 TB，仅可分段启动。正式存储策略为同盘预留至少 3 代空间、离线另存里程碑。在独立恢复验证通过之前不得回收上一代。配额不足即停，避免覆盖唯一可恢复副本。

## 6.3　实际复核命令

以下是独立命令组，先备好 data，使用空输出目录。--until 200 保持 cfg/cpu.json 中 S=1000。原始证据保存在 evidence，重跑输出写到 runs。

```bash
python train.py --out runs/A --probe
python train.py --out runs/B --probe
python train.py --out runs/S --until 100
python train.py --out runs/R --resume runs/S/step0000100-at0000100 --until 200
python verify.py runs/A --repeat runs/B --resume runs/R
python train.py --out runs/fault --resume runs/S/step0000100-at0000100 --until 112 --inject 102,104,106
```

〔测〕S 与 R 由两个独立进程执行。第 101–200 步逐步 loss 最大绝对误差 0。第 200 步比较 30 个模型张量、90 个 Adam 张量和 1 个 CPU RNG 张量，121 项全部相等。不是只比最终 PPL。故障注入的 step 可重复，因此 verify.py 会拒绝把该轨迹算作无故障 T1。

# 7　可执行参考实现与启动命令

**审阅入口**　[完整工程](https://github.com/czp3200-code/LLM/tree/pretrain/cm-3090) · [实现 ee4d7f7](https://github.com/czp3200-code/LLM/commit/ee4d7f74fddc5fefeed0ce4fc4fe8b0f5650a3a7) · [证据 4765c8c](https://github.com/czp3200-code/LLM/commit/4765c8c780223884f9d1e07ac677d6b12eae37d8)。以下命令以仓库为工作目录。先离线运行 audit.py。要重做同名实验，使用独立工作副本，保留原始证据目录不变。代码面板直接取自工程源文件，未运行的 GPU 分支在自检表单列。

| 依赖 | 实测 CPU | 目标 GPU |
|---|---|---|
| 系统和运行时 | Linux x86_64，Python 3.12.16，EPYC 9V74，2 个计算线程，单进程 | 5700X，DDR4 64 GB，RTX 3090，Windows 单进程或 Linux，多卡用 Linux |
| torch | 2.8.0+cpu | 2.8.0 的 cu126 wheel，驱动兼容性待上机检验 |
| HF 和数组库 | transformers 4.55.4、tokenizers 0.21.4、safetensors 0.6.2、numpy 2.3.5、psutil 7.2.2、huggingface-hub 0.36.2 | 同 requirements.txt。该清单锁直接依赖，尚未锁定每个转递依赖的 wheel 哈希 |
| 数据与种子 | 9 个书号和 9 个原文件 SHA-256，seed 20261220 | cuda-check 使用相同输入。正式模型用独立审核语料与 65,536 词表 |

## 7.1　Windows 本机，先做 T1/T3/T5/T12

```powershell
git clone --branch pretrain/cm-3090 --single-branch https://github.com/czp3200-code/LLM.git
Set-Location LLM
py -3.12 audit.py
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
$env:PYTHONHASHSEED = "20261220"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
.\.venv\Scripts\python.exe local.py --device cuda --out acceptance
```

local.py 的前置检查要求 CUDA 和 BF16 可用。首次运行从锁定地址下载纯文本并做哈希校验。版本改变会中止，不自动换语料。已有文件可放在 raw/书号.txt，文件名如 12.txt。若最后比较失败，保留 acceptance/A、B、R 三份日志。读取 max_allocated、max_reserved 与 GPU 名称，只有驱动设备匹配才可标成本机结果。每次使用新的 --out。3090 上的 CM 三种子命令见第 9.2 节。

**正式结构的本机试跑门槛**　先准备第 4 章的经过审查数据，试跑 100 步需至少 3,276,801 个训练 ID；完整试跑需超过 32,768,000。验证至少 8,193 个 ID。试跑输出路径必须未占用，monitor 对物理 index 0 检查 3090 型号，记录每秒空闲显存、已用显存、利用率、功耗、温度和主机余量。一次 nvidia-smi 查询和轮询可能漏过毫秒峰值，另取 PyTorch 高水位。脚本没有设置功耗、时钟或网络。

```powershell
.\.venv\Scripts\python.exe monitor.py --data prod --out pilot100 --until 100
.\.venv\Scripts\python.exe monitor.py --data prod --out pilot1000 --until 1000
```

1B 短试与正式全程的 batch 和 LR 不同。只有审查通过、预算获准且完整流已经过检查才使用以下正式入口。--until 是停在绝对更新号，按段保存。不会自动启动数百天任务。

```powershell
.\.venv\Scripts\python.exe train.py --config cfg/3090-1b.json --device cuda --data prod100b --out first100 --until 100
.\.venv\Scripts\python.exe train.py --config cfg/3090-1b.json --device cuda --data prod100b --out next100 --resume first100/step0000100-at0000100 --until 200
```

## 7.2　Linux CPU 与集群

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export PYTHONHASHSEED=20261220 OMP_NUM_THREADS=2
python prepare.py --raw raw --out data
python train.py --config cfg/cpu.json --device cpu --out demo --until 100
python tests.py
python pack_test.py
python fit.py
python local.py --device cpu --out acceptance
```

GPU 节点使用上一节 cu126 的安装索引。以下是可执行命令模板。在所有节点相同路径挂载代码、prod 和输出盘。第一条 pack 命令使用经全局批准的 full-reviewed/valid.jsonl 和 train-*.jsonl，prod 只提供冻结 tokenizer。这里按比整步预算更多的 token 预留一整个窗口，用以避免末尾不足。实施前实测该串行参考打包器的速度；在 1T 量级需要分片实现和跨片去重证明。

```bash
python stream_pack.py --vocab-dir prod --root full-reviewed --out prod100b --min-tokens 100000600065
torchrun --standalone --nproc-per-node=8 train.py --config cfg/1b.json --device cuda --data prod100b --out shared/one --until 100
python stream_pack.py --vocab-dir prod --root trillion-reviewed --out prod1t --min-tokens 1000001769473
```

8 节点示例使用 Slurm 分配的节点名称、节点号和作业号，脚本只在获得资源的集群执行。节点间需可达的 rendezvous 地址与不冲突的端口。用静态 rendezvous 保持原 rank 与节点对应，不对主机网络做配置修改。

```bash
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=29431
export PYTHONHASHSEED=20261220 OMP_NUM_THREADS=2
srun --nodes=8 --ntasks-per-node=1 bash -c 'torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$SLURM_NODEID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" train.py --config cfg/7b.json --device cuda --data prod1t --out shared/seven --until 100'
```

**确定性边界（T3）**　CPU 测试设定 Python、NumPy、torch 和 CUDA RNG，cuDNN deterministic=True、benchmark=False、TF32 关闭，use_deterministic_algorithms(True, warn_only=False)。数据不使用异步 worker。CUDA 验收另固定 cuBLAS workspace、NCCL Ring/Simple 和 SDPA math。NCCL 选择只约束算法，不能保障所有设备的归约顺序。正式 BF16 配置 deterministic=false，吞吐验收单独进行。若相对差 >1%，先核对源哈希、数据和每步 cursor，固定驱动、rank 拓扑和线程，比较首个分叉层，再分别排查 atomicAdd 非确定性、cuDNN 选择、融合内核和通信顺序。不得修改 lr 或 batch 换取达标。当前 CUDA 差值 ___，以 M3 回填。

## 7.3　HF 双向互转（T11）

| 原生名称 | HF key 或 config | 映射约束 |
|---|---|---|
| model.embed_tokens.weight，lm_head.weight | 同名 [V,D] | tie_word_embeddings=false。两矩阵独立，FP32 导出 |
| model.layers.i.self_attn.q_proj、k_proj、v_proj、o_proj 的 weight | 同名。Q/O [D,D]，K/V [KH,D] | 不拼 QKV，不做隐式转置，half-split RoPE |
| gate_proj、up_proj、down_proj 的 weight | 对应 mlp 子模块的 [F,D]、[F,D]、[D,F] | silu，mlp_bias=false |
| input_layernorm、post_attention_layernorm、model.norm | weight [D]，rms_norm_eps=10⁻⁵ | 无 bias，position embeddings 不存为参数 |
| d、layers、heads、kv、ff、theta、seq | hidden_size、num_hidden_layers、num_attention_heads、num_key_value_heads、intermediate_size、rope_theta、max_position_embeddings | config.json 采用 LlamaConfig。限制在本项目约定的 Llama 子集 |
| tokenizer 与 shard | tokenizer.json、tokenizer_config.json、special_tokens_map.json，model.safetensors.index.json 的 weight_map 与 total_size | 支持 HF 单文件或多分片。精确校验已冻结的 tokenizer 文件；即使只差序列化也会被拒 |

```bash
python bridge.py export --native demo/step0000100-at0000100 --hf hf --shard-mib 1
python bridge.py import --hf hf --native back --config cfg/cpu.json
python bridge.py verify --native demo/step0000100-at0000100 --hf hf --back back
python train.py --out from-hf --resume back --until 3
```

导出按名称从原生分片逐个在 CPU 复原，单个大张量不强行切碎，故最大 shard 大小是软上限。入站仅接收受支持结构的 FP32、FP16、BF16 safetensors，回到 FP32 master，禁止任意远程代码。若从本机正式 1B 的 2,048 长度迁到 4,096，需要先做上下文迁移验证，脚本不会绕过配置不匹配。**并行度独立指权重**。相同形状和上下文时，把来源的 world 改为实际目标并同步调整 accum、steps、budget，使用 torchrun 多 rank 执行 import。恢复新分片后为 step 0，不含旧优化器动量。已实测单卡布局的 CPU 往返与合成奇数行分片拼接，真实 FSDP2 跨 world 尚未实测。

## 7.4　源代码原件

以下文件共同构成可执行实现。依赖导入以仓库根为准。代码中的 [B,T,D] 是轴顺序，float() 明确数值敏感区。实现中没有未填函数体。报告中的显示片段由源文件直接嵌入，下载工程即可按上方命令执行。

[cfg/cpu.json](cfg/cpu.json) · [cfg/3090-pilot.json](cfg/3090-pilot.json) · [cfg/3090-1b.json](cfg/3090-1b.json) · [cfg/1b.json](cfg/1b.json) · [cfg/7b.json](cfg/7b.json) · [model.py](model.py) · [train.py](train.py) · [ckpt.py](ckpt.py) · [bridge.py](bridge.py) · [prepare.py](prepare.py) · [vocab.py](vocab.py) · [mix.py](mix.py) · [stream_pack.py](stream_pack.py) · [cm.py](cm.py) · [confirm.py](confirm.py) · [device_cm.py](device_cm.py) · [serial.py](serial.py) · [sparse.py](sparse.py) · [sweep.py](sweep.py) · [local.py](local.py) · [monitor.py](monitor.py) · [verify.py](verify.py) · [tests.py](tests.py) · [pack_test.py](pack_test.py) · [timeline.py](timeline.py) · [budget.py](budget.py) · [audit.py](audit.py)

<details>
<summary>cfg/cpu.json</summary>

```json
{
  "seed": 20261220,
  "vocab": 1024,
  "d": 128,
  "layers": 3,
  "heads": 4,
  "kv": 2,
  "ff": 352,
  "eps": 1e-05,
  "theta": 10000.0,
  "world": 1,
  "seq": 128,
  "micro": 8,
  "accum": 2,
  "budget": 2048000,
  "steps": 1000,
  "lr": 0.0015,
  "warm": 40,
  "min_ratio": 0.1,
  "wd": 0.1,
  "beta1": 0.9,
  "beta2": 0.95,
  "adam_eps": 1e-08,
  "clip": 1.0,
  "ce_chunk": 0,
  "deterministic": true,
  "bf16": false,
  "recompute": false,
  "save": 100,
  "eval_interval": 100,
  "eval_batches": 16,
  "mode": "books"
}
```

</details>

<details>
<summary>model.py</summary>

```python
"""[B,T] ids. D=width, A=query heads, K=KV heads, H=D/A, F=intermediate."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class RMS(nn.Module):
    def __init__(self,d,eps):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(d,dtype=torch.float32)) # [D]
        self.eps=eps
    def forward(self,x):
        z=x.float()                                               # [B,T,D]
        r=(z.square().mean(-1,keepdim=True)+self.eps).rsqrt()    # [B,T,1]
        return ((z*r)*self.weight.float()).to(x.dtype)            # [B,T,D]

def rotate(x,cs,sn):
    a,b=x.chunk(2,dim=-1)                                         # 2*[B,A or K,T,H/2]
    return x*cs+torch.cat((-b,a),-1)*sn                           # [B,A or K,T,H]

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c['d']
        self.a,self.k=c['heads'],c['kv']
        self.h=d//self.a
        assert d%self.a==0 and self.a%self.k==0 and not self.h%2
        self.theta=c['theta']
        self.q_proj=nn.Linear(d,d,bias=False)                     # [D,D]
        self.k_proj=nn.Linear(d,self.k*self.h,bias=False)         # [KH,D]
        self.v_proj=nn.Linear(d,self.k*self.h,bias=False)         # [KH,D]
        self.o_proj=nn.Linear(d,d,bias=False)                     # [D,D]
    def forward(self,x):
        b,t,d=x.shape                                             # [B,T,D]
        q=self.q_proj(x).view(b,t,self.a,self.h).transpose(1,2)   # [B,A,T,H]
        k=self.k_proj(x).view(b,t,self.k,self.h).transpose(1,2)   # [B,K,T,H]
        v=self.v_proj(x).view(b,t,self.k,self.h).transpose(1,2)   # [B,K,T,H]
        j=torch.arange(0,self.h,2,device=x.device,dtype=torch.float32) # [H/2]
        pos=torch.arange(t,device=x.device,dtype=torch.float32)   # [T]
        phi=torch.outer(pos,1.0/(self.theta**(j/self.h)))         # [T,H/2]
        a=torch.cat((phi,phi),-1)[None,None]                      # [1,1,T,H]
        cs,sn=a.cos().to(q.dtype),a.sin().to(q.dtype)             # [1,1,T,H]
        q=rotate(q,cs,sn)                                         # [B,A,T,H]
        k=rotate(k,cs,sn).repeat_interleave(self.a//self.k,1)     # [B,A,T,H]
        v=v.repeat_interleave(self.a//self.k,1)                   # [B,A,T,H]
        z=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True) # [B,A,T,H]
        return self.o_proj(z.transpose(1,2).reshape(b,t,d))       # [B,T,D]

class MLP(nn.Module):
    def __init__(self,d,f):
        super().__init__()
        self.gate_proj=nn.Linear(d,f,bias=False)                  # [F,D]
        self.up_proj=nn.Linear(d,f,bias=False)                    # [F,D]
        self.down_proj=nn.Linear(f,d,bias=False)                  # [D,F]
    def forward(self,x):
        z=F.silu(self.gate_proj(x))*self.up_proj(x)               # [B,T,F]
        return self.down_proj(z)                                 # [B,T,D]

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.input_layernorm=RMS(c['d'],c['eps'])
        self.self_attn=Attention(c)
        self.post_attention_layernorm=RMS(c['d'],c['eps'])
        self.mlp=MLP(c['d'],c['ff'])
    def forward(self,x):
        x=x+self.self_attn(self.input_layernorm(x))              # [B,T,D]
        return x+self.mlp(self.post_attention_layernorm(x))      # [B,T,D]

class Decoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.embed_tokens=nn.Embedding(c['vocab'],c['d'])          # [V,D]
        self.layers=nn.ModuleList(Block(c) for _ in range(c['layers']))
        self.norm=RMS(c['d'],c['eps'])
        self.recompute=c['recompute']
    def forward(self,ids):
        h=self.embed_tokens(ids)                                 # [B,T,D]
        for block in self.layers:
            if self.training and self.recompute:
                h=checkpoint(block,h,use_reentrant=False)         # [B,T,D]
            else:
                h=block(h)                                       # [B,T,D]
        return self.norm(h)                                      # [B,T,D]

class LM(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.model=Decoder(c)
        self.lm_head=nn.Linear(c['d'],c['vocab'],bias=False)      # [V,D]
        self.chunk=c['ce_chunk']
        with torch.no_grad():
            for n,p in self.named_parameters():
                if p.ndim>1:
                    s=0.02/math.sqrt(2*c['layers']) if n.endswith(('o_proj.weight','down_proj.weight')) else 0.02
                    nn.init.normal_(p,mean=0.,std=s)             # [out,in]
    def part(self,h,y):
        z=self.lm_head(h).float()                                # [C,V]
        return F.cross_entropy(z,y,reduction='sum')               # []
    def forward(self,x,y=None):
        h=self.model(x)                                          # [B,T,D]
        if y is None: return self.lm_head(h)                     # [B,T,V]
        h=h.flatten(0,1)                                         # [BT,D]
        y=y.reshape(-1)                                          # [BT]
        if not self.chunk: return self.part(h,y)/y.numel()       # []
        loss=torch.zeros((),device=x.device,dtype=torch.float32)
        for u,v in zip(h.split(self.chunk),y.split(self.chunk)):
            term=checkpoint(self.part,u,v,use_reentrant=False) if self.training else self.part(u,v) # []
            loss=loss+term                                       # []
        return loss/y.numel()                                    # []
```

</details>

<details>
<summary>train.py</summary>

```python
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, math, random, json, time, statistics, sys, platform, hashlib
from contextlib import nullcontext
from pathlib import Path
import numpy as np, torch, psutil
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy
from safetensors.torch import save_file
from model import LM
from ckpt import save,restore,hashfile,sync,local,write

def setup(c,device,threads):
    w=int(os.environ.get('WORLD_SIZE','1'))
    rank=int(os.environ.get('RANK','0'))
    if w!=c['world']: raise ValueError('WORLD_SIZE != config.world')
    cuda=device=='cuda'
    dev=torch.device('cuda',int(os.environ.get('LOCAL_RANK','0'))) if cuda else torch.device('cpu')
    if cuda:
        torch.cuda.set_device(dev)
        if c['bf16'] and not torch.cuda.is_bf16_supported(): raise ValueError('BF16 unavailable')
    elif c['bf16']: raise ValueError('this BF16 profile requires CUDA')
    torch.set_num_threads(threads)
    det=c['deterministic']
    if det and cuda:
        os.environ['NCCL_ALGO']='Ring'
        os.environ['NCCL_PROTO']='Simple'
        if os.environ['CUBLAS_WORKSPACE_CONFIG']!=':4096:8': raise ValueError('cuBLAS workspace')
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if w>1: dist.init_process_group(backend='nccl' if cuda else 'gloo')
    seed=c['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda: torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(det,warn_only=False)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=det
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return dev,w,rank
def build(c,dev,w):
    base=LM(c).float()                                          # FP32 master weights
    if w>1 and dev.type=='cuda':
        mp=MixedPrecisionPolicy(param_dtype=torch.bfloat16 if c['bf16'] else torch.float32,reduce_dtype=torch.float32)
        for layer in base.model.layers:
            fully_shard(layer,mp_policy=mp,reshard_after_forward=True)
        fully_shard(base,mp_policy=mp,reshard_after_forward=True)
        net,kind=base,'fsdp2'
    else:
        base.to(device=dev,dtype=torch.float32)
        net,kind=(DistributedDataParallel(base),'ddp') if w>1 else (base,'single')
    groups=[{'params':[v for v in base.parameters() if (v.ndim>=2)==decay],
             'weight_decay':c['wd'] if decay else 0.} for decay in [True,False]]
    opt=torch.optim.AdamW(groups,lr=c['lr'],betas=(c['beta1'],c['beta2']),eps=c['adam_eps'],foreach=False,fused=False)
    return base,net,kind,opt

def schedule(c,i):
    if i<=c['warm']: return c['lr']*i/c['warm']
    z=(i-c['warm'])/(c['steps']-c['warm'])
    return c['lr']*(c['min_ratio']+(1-c['min_ratio'])*.5*(1+math.cos(math.pi*z)))
class Stream:
    def __init__(self,root,c):
        self.c=c
        meta=json.loads((root/'meta.json').read_text())
        if (meta['mode'],meta['vocab'])!=(c['mode'],c['vocab']): raise ValueError('wrong data')
        self.sha=meta['sha256']
        for n,h in self.sha.items():
            if hashfile(root/n)!=h: raise ValueError('data checksum '+n)
        self.train=np.memmap(root/'train.bin',mode='r',dtype='<u4')
        self.valid=np.memmap(root/'valid.bin',mode='r',dtype='<u4')
        self.n=(len(self.train)-1)//c['seq']
        if self.n<c['world']*c['micro']*c['accum']: raise ValueError('train < global batch')
        if len(self.valid)<=c['eval_batches']*c['world']*c['micro']*c['seq']: raise ValueError('short eval')
        self.epochs={}
    def pos(self,j):
        ep,x=divmod(j,self.n)
        if ep not in self.epochs:
            g=random.Random(self.c['seed']+ep*100003)
            a=g.randrange(1,self.n)
            while math.gcd(a,self.n)!=1: a=g.randrange(1,self.n)
            self.epochs[ep]=(a,g.randrange(self.n))
        a,b=self.epochs[ep]
        return (a*x+b)%self.n
    def batch(self,which,j,r,dev):
        m,s,w=self.c['micro'],self.c['seq'],self.c['world']
        a=getattr(self,which)                                    # [N]
        u=(j*w+r)*m
        ids=[self.pos(t) if which=='train' else t for t in range(u,u+m)]
        z=np.stack([a[i*s:i*s+s+1] for i in ids])                # [B,T+1]
        t=torch.as_tensor(z.astype(np.int64),device=dev)         # [B,T+1] int64
        return t[:,:-1],t[:,1:]                                 # [B,T],[B,T]
def avg(t,w):
    if w>1:
        dist.all_reduce(t)
        t.div_(w)
    return t.item()
def amp(c,dev):
    return torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=c['bf16'],cache_enabled=False)
@torch.no_grad()
def evaluate(net,stream,dev,c,w,rank):
    net.eval()
    z=torch.zeros((),device=dev,dtype=torch.float64)
    for j in range(c['eval_batches']):
        x,y=stream.batch('valid',j,rank,dev)                     # [B,T]
        with amp(c,dev): z.add_(net(x,y).double())                # []
    net.train()
    return avg(z/c['eval_batches'],w)
def event(s,loss,gn,c):
    hist=s['hist']
    med=statistics.median(hist) if hist else 0.
    mad=statistics.median(abs(x-med) for x in hist) if hist else 0.
    limit=med+max(.5,.2*med,8*1.4826*mad)
    bad=not math.isfinite(loss+gn) or (len(hist)>=20 and loss>limit) or gn>100*c['clip']
    s['recent']=(s['recent']+[int(bad)])[-10:]
    if bad:
        s['scale']=max(.125,s['scale']*.5)
        s['cool']=20
        return 'rollback' if sum(s['recent'])>=3 else 'skip'
    s['hist']=(hist+[loss])[-50:]
    s['norms']=(s['norms']+[gn])[-50:]
    if s['cool']>0: s['cool']-=1
    elif s['scale']<1: s['scale']=min(1.,s['scale']*1.05)
    return 'update'
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--config',default='cfg/cpu.json')
    arg.add_argument('--data',type=Path,default=Path('data'))
    arg.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    arg.add_argument('--out',type=Path,required=True)
    arg.add_argument('--resume',type=Path)
    arg.add_argument('--until',type=int)
    arg.add_argument('--threads',type=int,default=2)
    arg.add_argument('--probe',action='store_true')
    arg.add_argument('--inject',default='')
    arg.add_argument('--profile',action='store_true')
    a=arg.parse_args()
    c=json.loads(Path(a.config).read_text())
    dev,w,r=setup(c,a.device,a.threads)
    out=a.out
    if r==0: out.mkdir(exist_ok=False,parents=True)
    sync()
    stream=Stream(a.data,c)
    base,net,kind,opt=build(c,dev,w)
    nt=c['micro']*c['seq']*w*c['accum']
    if c['steps']!=math.ceil(c['budget']/nt): raise ValueError('check budget')
    stop=a.until or c['steps']
    if not 1<=stop<=c['steps']: raise ValueError('until')
    s=dict(step=0,cursor=0,hist=[],norms=[],recent=[],cool=0,scale=1.,rollbacks=0)
    if a.resume: s=restore(a.resume,base,opt,c,r,w,kind,stream.sha)
    if s['step']>=stop: raise ValueError('stop <= restored step')
    latest=a.resume
    proc=psutil.Process()
    def emit(**fields):
        if r==0:
            with (out/'trace.jsonl').open('a') as f: print(json.dumps(fields,allow_nan=False),file=f)
            if fields['event']!='train' or fields['step']%100==0: print(json.dumps(fields),flush=True)
    if a.probe and (w!=1 or c['vocab']!=1024): raise ValueError('probe for fixture only')
    if a.inject and c['mode']!='books': raise ValueError('fixture only')
    faults=set(int(t) for t in a.inject.split(',') if t)
    if r==0:
        write(out/'run.json',dict(args=sys.argv,torch=str(torch.__version__),python=sys.version,
            device=torch.cuda.get_device_name(dev) if dev.type=='cuda' else platform.machine(),
            threads=torch.get_num_threads(),kind=kind,world=w,config=c,sha=stream.sha,
            params=sum(v.numel() for v in base.parameters()),cuda=torch.version.cuda,
            source={n:hashfile(n) for n in ['train.py','model.py','ckpt.py']}))
    def check():
        z=evaluate(net,stream,dev,c,w,r)
        if not math.isfinite(z): raise RuntimeError('eval invalid')
        emit(event='eval',step=s['step'],val=z,ppl=math.exp(z))
    check()
    if dev.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tic=time.perf_counter()
    start=s['step']
    total=0.
    prof=None
    if a.profile:
        prof=torch.profiler.profile(schedule=torch.profiler.schedule(wait=2,warmup=2,active=5,repeat=1),
                 on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out/'trace'),worker_name=f'rank{r}'),record_shapes=True)
        prof.start()
    while s['step']<stop:
        t0=time.perf_counter()
        i=s['step']+1
        lr=schedule(c,i)*s['scale']
        for g in opt.param_groups: g['lr']=lr
        opt.zero_grad(set_to_none=True)
        val=torch.zeros((),device=dev,dtype=torch.float32)
        for j in range(c['accum']):
            x,y=stream.batch('train',s['cursor']*c['accum']+j,r,dev) # [B,T]
            last=j==c['accum']-1
            ctx=net.no_sync() if kind=='ddp' and not last else nullcontext()
            with ctx:
                with amp(c,dev): loss=net(x,y)/c['accum']          # []
                val.add_(loss.detach().float())                    # []
                loss.backward()
        s['cursor']+=1
        value=avg(val,w)
        if s['cursor'] in faults: value=float('inf')
        cap=c['clip']
        if len(s['norms'])>=20: cap=max(.25*cap,min(cap,2*statistics.median(s['norms'])))
        norm=torch.nn.utils.clip_grad_norm_(base.parameters(),cap,foreach=False)
        gn=float(norm.full_tensor().item() if hasattr(norm,'full_tensor') else norm.item())
        act=event(s,value,gn,c)
        if act!='update':
            opt.zero_grad(set_to_none=True)
            emit(event=act,step=i,cursor=s['cursor'],value=value if math.isfinite(value) else None,
                 norm=gn if math.isfinite(gn) else None,scale=s['scale'])
            if act=='rollback':
                if not latest or s['rollbacks']>=2: raise RuntimeError('no safe restart')
                old=s
                s=restore(latest,base,opt,c,r,w,kind,stream.sha)
                s.update(cursor=old['cursor'],rollbacks=old['rollbacks']+1,recent=[],cool=20,scale=old['scale'])
                emit(event='restored',step=s['step'],cursor=s['cursor'])
            continue
        opt.step()
        s['step']=i
        if dev.type=='cuda': torch.cuda.synchronize()
        dt=time.perf_counter()-t0
        total+=dt
        emit(event='train',step=i,cursor=s['cursor'],loss=value,lr=lr,gn=gn,clip=cap,seconds=dt,
             tok_s=nt/dt,rss=proc.memory_info().rss,allocated=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None,
             reserved=torch.cuda.max_memory_reserved(dev) if dev.type=='cuda' else None)
        if prof is not None: prof.step()
        if a.probe and i%20==0:
            save_file({n:p.detach().cpu().contiguous() for n,p in base.named_parameters()},str(out/f'probe{i}.safetensors'))
        if i%c['eval_interval']==0 or i==stop: check()
        if i%c['save']==0 or i==stop:
            p=out/f'step{i:07d}-at{s["cursor"]:07d}'
            save(p,base,opt,c,s,r,w,kind,stream.sha)
            if not any(s['recent']) and s['cool']==0: latest=p
    if prof is not None: prof.stop()
    elapsed=time.perf_counter()-tic
    emit(event='finish',step=stop,wall=elapsed,update_seconds=total,net_tok_s=nt*(stop-start)/total,wall_tok_s=nt*(stop-start)/elapsed)
    if w>1: dist.destroy_process_group()
if __name__=='__main__': main()
```

</details>

<details>
<summary>ckpt.py</summary>

```python
"""Atomic local/shared filesystem snapshot. Validate manifest against a trusted copy before transport."""
from pathlib import Path
import json,hashlib,os,random
import torch, numpy as np
import torch.distributed as dist
from safetensors.torch import save_file,load_file

def hashfile(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def local(t):
    return t.to_local() if hasattr(t,'to_local') else t
def sync():
    if dist.is_initialized(): dist.barrier()
def atomic(p,body):
    p=Path(p)
    q=p.with_suffix(p.suffix+'.tmp')
    with q.open('wb') as f:
        f.write(body.encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(q,p)
def write(p,obj):
    atomic(p,json.dumps(obj,sort_keys=True,allow_nan=False,indent=2))
def manifest(p,verify=True):
    p=Path(p)
    if hashfile(p/'index.json')!=(p/'COMMITTED').read_text().strip(): raise ValueError('index checksum')
    d=json.loads((p/'index.json').read_text())
    if d['schema']!=1: raise ValueError('schema')
    if verify:
        for n,h in d['files'].items():
            if Path(n).name!=n or hashfile(p/n)!=h: raise ValueError('shard checksum '+n)
    return d
def save(p,model,opt,c,state,rank,world,kind,data_sha):
    p=Path(p)
    if rank==0: p.mkdir(parents=True,exist_ok=False)
    sync()
    ts={'cpu_rng':torch.get_rng_state()}
    if torch.cuda.is_available() and next(model.parameters()).is_cuda: ts['cuda_rng']=torch.cuda.get_rng_state()
    catalog={}
    for n,v in model.named_parameters():
        ts['model.'+n]=local(v.detach()).cpu().contiguous()        # [local rows,...]
        catalog[n]=dict(shape=list(v.shape),dtype=str(v.dtype))
        for k,t in opt.state.get(v,{}).items():
            ts['adam.'+k+'.'+n]=local(t.detach()).cpu().contiguous() # scalar or shard
    path=p/f'r{rank:05}.safetensors'
    save_file(ts,str(path)+'.tmp',metadata={'format':'pt'})
    os.replace(str(path)+'.tmp',path)
    rng=np.random.get_state()
    write(p/f'r{rank:05}.json',{'random':random.getstate(),'numpy':[rng[0],rng[1].tolist(),*rng[2:]],'hash':hashfile(path)})
    sync()
    if rank==0:
        files={}
        for r in range(world):
            stem=f'r{r:05}'
            q=p/(stem+'.json')
            files[q.name]=hashfile(q)
            files[stem+'.safetensors']=json.loads(q.read_text())['hash']
        idx=dict(schema=1,torch=str(torch.__version__),kind=kind,world=world,axis=0 if kind=='fsdp2' else None,
                 catalog=catalog,config=c,state=state,data=data_sha,files=files)
        write(p/'index.json',idx)
        atomic(p/'COMMITTED',hashfile(p/'index.json'))
    sync()
def tuples(x):
    return tuple(tuples(i) for i in x) if isinstance(x,list) else x
@torch.no_grad()
def restore(p,model,opt,c,rank,world,kind,data_sha):
    p=Path(p)
    idx=manifest(p,False)
    if (idx['config'],idx['world'],idx['kind'],idx['data'],idx['torch'])!=(c,world,kind,data_sha,str(torch.__version__)):
        raise ValueError('resume metadata mismatch')
    stem=f'r{rank:05}'
    for ext in ('.json','.safetensors'):
        if hashfile(p/(stem+ext))!=idx['files'][stem+ext]: raise ValueError('shard checksum')
    t=load_file(str(p/(stem+'.safetensors')),device='cpu')
    for n,v in model.named_parameters():
        dst=local(v.detach())                                    # [local rows,...]
        src=t['model.'+n]                                        # [local rows,...]
        if dst.shape!=src.shape or dst.dtype!=src.dtype: raise ValueError(n)
        dst.copy_(src)
        opt.state.pop(v,None)
        if idx['state']['step']>0:
            q=opt.state[v]
            q['step']=t['adam.step.'+n].clone()                 # [] CPU
            for k in ('exp_avg','exp_avg_sq'):
                q[k]=torch.empty_like(v)                         # DTensor or Tensor
                local(q[k]).copy_(t['adam.'+k+'.'+n])
    d=json.loads((p/(stem+'.json')).read_text())
    random.setstate(tuples(d['random']))
    z=d['numpy']
    np.random.set_state((z[0],np.array(z[1],np.uint32),*z[2:]))
    torch.set_rng_state(t['cpu_rng'])
    if 'cuda_rng' in t: torch.cuda.set_rng_state(t['cuda_rng'])
    sync()
    return idx['state']
```

</details>

<details>
<summary>bridge.py</summary>

```python
"""Exact Llama-family interchange. Native restart and HF weights-only initialization are separate."""
import argparse, json, os, shutil, hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer,AutoModelForCausalLM,LlamaConfig
from ckpt import manifest,local,save,hashfile,write,sync
from model import LM
from train import setup,build,Stream

def hfconfig(c):
    return LlamaConfig(vocab_size=c['vocab'],hidden_size=c['d'],num_hidden_layers=c['layers'],
        num_attention_heads=c['heads'],num_key_value_heads=c['kv'],intermediate_size=c['ff'],
        head_dim=c['d']//c['heads'],hidden_act='silu',rms_norm_eps=c['eps'],rope_theta=c['theta'],
        tie_word_embeddings=False,max_position_embeddings=c['seq'],attention_dropout=0.,
        pad_token_id=0,bos_token_id=1,eos_token_id=2,attention_bias=False,mlp_bias=False,
        use_cache=True,architectures=['LlamaForCausalLM'],torch_dtype='float32')
def portable_tokenizer(root):
    t=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    if [t.pad_token_id,t.bos_token_id,t.eos_token_id,t.unk_token_id]!=[0,1,2,3]: raise ValueError('special ids')
    return t
def native_tensor(root,idx,key):
    parts=idx['world'] if idx['kind']=='fsdp2' else 1
    vv=[]
    for r in range(parts):
        with safe_open(str(root/f'r{r:05}.safetensors'),framework='pt',device='cpu') as f:
            vv.append(f.get_tensor('model.'+key))                 # [rows_r,...]
    full=torch.cat(vv,0) if len(vv)>1 else vv[0]                  # [global_rows,...]
    if list(full.shape)!=idx['catalog'][key]['shape'] or full.dtype!=torch.float32: raise ValueError(key)
    return full
def export(root,out,data,limit):
    idx=manifest(root)
    c=idx['config']
    if idx['data']!=json.loads((data/'meta.json').read_text())['sha256']: raise ValueError('data mismatch')
    out.mkdir(parents=True,exist_ok=False)
    hfconfig(c).save_pretrained(out)
    for n in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json'):
        if hashfile(data/n)!=idx['data'][n]: raise ValueError(n)
        shutil.copyfile(data/n,out/n)
    if len(portable_tokenizer(out))!=c['vocab']: raise ValueError('vocab')
    chunks=[[]]
    total=size=0
    for key,v in idx['catalog'].items():
        nb=4
        for d in v['shape']: nb*=d
        if size+nb>limit and chunks[-1]:
            chunks.append([])
            size=0
        chunks[-1].append(key)
        size+=nb
        total+=nb
    mapping={}
    for j,keys in enumerate(chunks,1):
        name=f'model-{j:05d}-of-{len(chunks):05d}.safetensors'
        buf={k:native_tensor(root,idx,k) for k in keys}
        save_file(buf,str(out/name),metadata={'format':'pt'})
        mapping.update(dict.fromkeys(keys,name))
        del buf
    write(out/'model.safetensors.index.json',{'metadata':{'total_size':total},'weight_map':mapping})
    write(out/'SHA256.json',{p.name:hashfile(p) for p in out.iterdir() if p.is_file()})
    print('HF export',len(chunks),'shards',total,'bytes')
def weight_map(root):
    index=root/'model.safetensors.index.json'
    if index.is_file(): return json.loads(index.read_text())['weight_map']
    with safe_open(str(root/'model.safetensors'),framework='pt',device='cpu') as f:
        return dict.fromkeys(f.keys(),'model.safetensors')
def checkhf(root,c,data):
    if (root/'SHA256.json').exists():
        for n,h in json.loads((root/'SHA256.json').read_text()).items():
            if n!=Path(n).name or hashfile(root/n)!=h: raise ValueError(n)
    cfg=LlamaConfig.from_pretrained(root,local_files_only=True)
    ref=hfconfig(c)
    for k in ['model_type','hidden_act','hidden_size','head_dim','vocab_size','num_hidden_layers','num_attention_heads','num_key_value_heads','intermediate_size','rope_theta','rope_scaling','rms_norm_eps','attention_bias','mlp_bias','tie_word_embeddings','max_position_embeddings','pad_token_id','bos_token_id','eos_token_id']:
        if getattr(cfg,k)!=getattr(ref,k): raise ValueError('unsupported architecture '+k)
    if len(portable_tokenizer(root))!=c['vocab'] or hashfile(root/'tokenizer.json')!=hashfile(data/'tokenizer.json'):
        raise ValueError('different tokenizer')
    for n in ['special_tokens_map.json','tokenizer_config.json']:
        if hashfile(root/n)!=hashfile(data/n): raise ValueError(n)
@torch.no_grad()
def import_hf(root,out,data,c,device):
    dev,w,r=setup(c,device,2)
    checkhf(root,c,data)
    stream=Stream(data,c)
    model,net,kind,opt=build(c,dev,w)
    m=weight_map(root)
    if set(m)!=set(dict(model.named_parameters())): raise ValueError('keys')
    for k,p in model.named_parameters():
        if Path(m[k]).name!=m[k]: raise ValueError('nonlocal shard')
        with safe_open(str(root/m[k]),framework='pt',device='cpu') as f:
            t=f.get_slice(k)
            if tuple(t.get_shape())!=tuple(p.shape): raise ValueError(k)
            size=(p.shape[0]+w-1)//w if kind=='fsdp2' else p.shape[0]
            lo=r*size if kind=='fsdp2' else 0
            q=t[lo:lo+size]                                      # [local rows,...]
            if q.shape!=local(p).shape or q.dtype not in (torch.float32,torch.float16,torch.bfloat16): raise ValueError(k)
            local(p).copy_(q.float())
    s=dict(step=0,cursor=0,hist=[],norms=[],recent=[],cool=0,scale=1.,rollbacks=0)
    save(out,model,opt,c,s,r,w,kind,stream.sha)
    if r==0: print('native weights only',kind,w,'step',s['step'])
    if w>1: torch.distributed.destroy_process_group()
@torch.inference_mode()
def compare(native,hf,back,data):
    torch.set_num_threads(2)
    first=manifest(native)
    last=manifest(back)
    c=first['config']
    checkhf(hf,c,data)
    m=LM(c).eval()
    for k,p in m.named_parameters():
        src=native_tensor(native,first,k)
        if not torch.equal(src,native_tensor(back,last,k)): raise AssertionError(k)
        p.copy_(src)
    mod=AutoModelForCausalLM.from_pretrained(hf,local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.float32,attn_implementation='eager',use_safetensors=True).eval()
    t=portable_tokenizer(hf)
    sample='词表 round trip 😀!\n'
    ids=t.encode(sample,add_special_tokens=False)
    assert t.decode(ids,clean_up_tokenization_spaces=False)==sample
    x=torch.tensor([[1,*ids,2]],dtype=torch.long,device='cpu')     # [1,T]
    f=m(x)
    g=mod(input_ids=x,use_cache=False).logits                    # [1,T,V]
    err=(f-g).abs().max().item()
    torch.testing.assert_close(f,g,rtol=1e-5,atol=1e-5)
    print(json.dumps(dict(keys=len(first['catalog']),shape=list(f.shape),max_abs=err,weights_equal=True,tokenizer=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['export','import','verify'])
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--hf',type=Path,required=True)
    p.add_argument('--back',type=Path)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--config',type=Path,default=Path('cfg/cpu.json'))
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--shard-mib',default=1024,type=int)
    a=p.parse_args()
    if a.op=='export': export(a.native,a.hf,a.data,a.shard_mib*2**20)
    if a.op=='import': import_hf(a.hf,a.native,a.data,json.loads(a.config.read_text()),a.device)
    if a.op=='verify':
        if not a.back: p.error('verify requires --back')
        compare(a.native,a.hf,a.back,a.data)
```

</details>

<details>
<summary>prepare.py</summary>

```python
"""Train-only byte BPE. A frozen download manifest or reviewed JSONL is required."""
import os, re, json, argparse, hashlib, itertools, urllib.request, unicodedata
from pathlib import Path
import numpy as np
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
from transformers import PreTrainedTokenizerFast

special=['<pad>','<s>','</s>','<unk>']
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).split())
def grams(s):
    w=s.casefold().split()
    for i in range(len(w)-12):
        yield hashlib.blake2b(' '.join(w[i:i+13]).encode(),digest_size=16).digest()
def books(root,split):
    root.mkdir(exist_ok=True,parents=True)
    for i,h in json.loads(Path('books.json').read_text()).items():
        if (i=='12') != (split=='valid'): continue
        p=root/(i+'.txt')
        if not p.exists():
            b=urllib.request.urlopen(f'https://www.gutenberg.org/files/{i}/{i}-0.txt',timeout=90).read()
            if hashlib.sha256(b).hexdigest()!=h: raise ValueError('edition changed '+i)
            p.write_bytes(b)
        if sha(p)!=h: raise ValueError('bad input '+str(p))
        t=p.read_text(encoding='utf-8-sig')
        m=re.search(r'(?ims)^\*\*\* START OF .*?\*\*\*\s*(.*?)^\*\*\* END OF ',t)
        if not m: raise ValueError(i)
        for s in re.split(r'\n\s*\n',m[1]):
            if len(norm(s))>=48: yield norm(s)
def reviewed(root,split):
    with (root/(split+'.jsonl')).open(encoding='utf-8') as f:
        for l in f:
            r=json.loads(l)
            if not r.get('source_id') or not r.get('rights_id') or r.get('review')!='approved':
                raise ValueError('unapproved input')
            yield norm(r['text'])
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--raw',type=Path,default=Path('raw'))
    a.add_argument('--out',type=Path,default=Path('data'))
    a.add_argument('--reviewed',action='store_true')
    a.add_argument('--vocab',type=int,default=1024)
    a.add_argument('--sample',type=int,default=2000000)
    args=a.parse_args()
    get=reviewed if args.reviewed else books
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if (out/'meta.json').exists(): raise FileExistsError('use a fresh --out')
    seen=set()
    deny=set()
    stat={'mode':'reviewed' if args.reviewed else 'books','duplicates':0,'overlap13':0,'filtered':0}
    for split in ('valid','train'):
        count=0
        with (out/(split+'.clean')).open('w',encoding='utf8',newline='\n') as f:
            for s in get(args.raw,split):
                if not s or any(t in s for t in special) or re.search(r'[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\d{10,19}(?!\d)',s):
                    stat['filtered']+=1
                    continue
                k=hashlib.sha256(s.casefold().encode()).digest()
                if k in seen:
                    stat['duplicates']+=1
                    continue
                if split=='valid': deny.update(grams(s))
                elif any(x in deny for x in grams(s)):
                    stat['overlap13']+=1
                    continue
                seen.add(k)
                f.write(s+'\n')
                count+=1
        stat[split+'_rows']=count
    def lines(split):
        with (out/(split+'.clean')).open(encoding='utf8') as f:
            for s in f: yield s.rstrip('\n')
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=args.vocab,special_tokens=special,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),min_frequency=2,show_progress=False)
    tok.train_from_iterator(itertools.islice(lines('train'),args.sample),trainer=trainer)
    if tok.get_vocab_size()!=args.vocab: raise ValueError('too few distinct pairs for requested vocabulary')
    sample='中文 Δ 😀\nZ'
    assert tok.decode(tok.encode(sample).ids)==sample and all(tok.token_to_id(t)==i for i,t in enumerate(special))
    hf=PreTrainedTokenizerFast(tokenizer_object=tok, pad_token=special[0],bos_token=special[1],eos_token=special[2],unk_token=special[3],clean_up_tokenization_spaces=False)
    hf.save_pretrained(out)
    for split in ('train','valid'):
        size=0
        with (out/(split+'.bin')).open('wb') as f:
            for s in lines(split):
                ids=[1,*tok.encode(s).ids,2]
                if 3 in ids: raise ValueError('byte coverage')
                np.asarray(ids,dtype='<u4').tofile(f)
                size+=len(ids)
        stat[split+'_tokens']=size
        (out/(split+'.clean')).unlink()
    stat['vocab']=len(hf)
    stat['sha256']={name:sha(out/name) for name in ['train.bin','valid.bin','tokenizer.json','tokenizer_config.json','special_tokens_map.json']}
    (out/'meta.json').write_text(json.dumps(stat,indent=2))
    print(json.dumps(stat))
if __name__=='__main__': main()
```

</details>

<details>
<summary>cm.py</summary>

```python
"""Held-out CM audit. Every arm uses an identical causal frame; count index never sees validation."""
import json, math, time, statistics, argparse, hashlib
from pathlib import Path
import torch, numpy as np
from safetensors.torch import load_file
from model import LM
from ckpt import hashfile
from time import perf_counter as timer

class Count3:
    """Witten-Bell-style interpolation. Only score the requested next ID; never index the held-out corpus."""
    def __init__(self,tr,v):
        x=tr.astype(np.int64)
        self.v=v
        self.u=(np.bincount(x,minlength=v)+.1)/(len(x)+v*.1)   # [V]
        self.b=np.bincount(x[:-1]*v+x[1:],minlength=v*v).reshape(v,v) # [V,V]
        self.bs=self.b.sum(1)                                    # [V]
        self.bt=np.maximum(1,(self.b!=0).sum(1))                 # [V]
        key=(x[:-2]*v+x[1:-1])*v+x[2:]                          # [N-2]
        self.keys,self.vals=np.unique(key,return_counts=True)    # [distinct triples]
        self.ts=np.bincount(key//v,minlength=v*v)                # [V*V]
        self.tt=np.maximum(1,np.bincount(self.keys//v,minlength=v*v))
    def score(self,x,y):
        v=self.v
        u=self.u[y]                                              # [B,T]
        b=(self.b[x,y]+self.bt[x]*u)/(self.bs[x]+self.bt[x])     # [B,T]
        ctx=x[:,:-1]*v+x[:,1:]                                  # [B,T-1]
        key=ctx*v+y[:,1:]                                        # [B,T-1]
        j=np.minimum(np.searchsorted(self.keys,key),len(self.keys)-1)
        n=np.where(self.keys[j]==key,self.vals[j],0)
        b[:,1:]=(n+self.tt[ctx]*b[:,1:])/(self.ts[ctx]+self.tt[ctx])
        return b
    def nbytes(self):
        return sum(t.nbytes for t in vars(self).values() if isinstance(t,np.ndarray))
def ppl(p):
    return np.exp(-np.log(p.astype(np.float64)).reshape(2,-1).mean(axis=1)).tolist()
def estimate(c):
    d,k,a,l,f,v,t=[c[x] for x in ('d','kv','heads','layers','ff','vocab','seq')]
    mat=l*(2*d*d+2*d*d*k//a+3*d*f)+v*d
    return 6*mat+6*l*d*(t+1)                                    # train matmul FLOPs/token with causal triangle
def targets(P,grid,k):
    out={}
    for goal in grid:
        count=0
        for row in P:
            count=count+1 if max(row[k])<=goal else 0
            if count==2:
                out[str(goal)]={'confirm':row['step'],'train_s':row['train_s'],'train_F':row['train_F'],
                   'neural_eval_s':row['eval_s'],'evals':row['step']//20}
                break
    return out
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pairs',type=int,default=3)
    ap.add_argument('--until',type=int,default=1000)
    ap.add_argument('--out',default='evidence/cm.json')
    ap.add_argument('--data',type=Path,default=Path('data'))
    a=ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    meta=json.loads((a.data/'meta.json').read_text())
    assert meta['mode']=='books' and meta['vocab']==1024
    for n,h in meta['sha256'].items(): assert hashfile(a.data/n)==h
    start=timer()
    tr=np.fromfile(a.data/'train.bin','<u4')
    engine=Count3(tr,1024)
    build=timer()-start
    raw=np.fromfile(a.data/'valid.bin','<u4').astype(np.int64)
    n=16384
    assert len(raw)>2*(n+1)
    q=np.stack((raw[:n+1],raw[-n-1:]))
    x=q[:,:-1].reshape(-1,128).copy()                            # [256,128]
    y=q[:,1:].reshape(-1,128).copy()                             # [256,128]
    t=timer()
    p=engine.score(x,y)
    lookup=timer()-t
    # Normalization on known and rare histories, including row starts.
    z=np.arange(1024)
    for pair in [[1,77],[178,526],[3,0]]:
        hx=np.tile(pair,(1024,1))
        yy=np.stack([z,z],axis=1)
        assert np.allclose(engine.score(hx,yy).sum(axis=0),1.,atol=1e-10)
    protocol=json.loads(Path('protocol.json').read_text())
    grid=protocol['PPL_grid']+[80,70,60,55,50,45,40,39,38,37,36,35,30]
    res=dict(index_s=build,lookup_s=lookup,bytes=engine.nbytes(),count_only=ppl(p),protocol=hashfile('protocol.json'),
             exploratory_below=100,arms={},ratios={})
    X,Y=torch.from_numpy(x),torch.from_numpy(y)
    for i in range(a.pairs):
        for arm,name in [('base','A' if i==0 else 'base'+str(i)),('compact','compact'+str(i))]:
            root=Path('runs',name)
            obj=json.loads((root/'run.json').read_text())
            c=obj['config']
            assert obj['sha']==meta['sha256'] and c['seed']==20261220+i
            model=LM(c).eval()
            log=[j for j in map(json.loads,(root/'trace.jsonl').read_text().splitlines()) if j['event']=='train']
            assert all(s['step']==s['cursor']==j+1 for j,s in enumerate(log))
            seconds=np.cumsum([j['seconds'] for j in log])
            rows=[]
            cum=0.
            for s in range(20,a.until+1,20):
                model.load_state_dict(load_file(str(root/f'probe{s}.safetensors')),strict=True)
                t=timer()
                batch=[]
                for xx,yy in zip(X.split(8),Y.split(8)):
                    z=model(xx).softmax(-1)                       # [8,128,V]
                    batch.append(z.gather(-1,yy.unsqueeze(-1)).squeeze(-1)) # [8,128]
                neural=torch.cat(batch).numpy()
                dt=timer()-t
                cum+=dt
                rows.append(dict(step=s,train_s=seconds[s-1],train_F=estimate(c)*2048*s,neural=ppl(neural),
                                 mix=ppl(.5*neural+.5*p),eval_s=cum,once_s=dt))
            res['arms'][name]=dict(seed=c['seed'],config=c,flops_token=estimate(c),neural=targets(rows,grid,'neural'),
                                   mix=targets(rows,grid,'mix'),rows=rows)
        base=res['arms']['A' if i==0 else 'base'+str(i)]
        compact=res['arms']['compact'+str(i)]
        for g,u in base['neural'].items():
            for key,other,method in [('compact',compact,'neural'),('base+count',base,'mix'),('compact+count',compact,'mix')]:
                if g not in other[method]: continue
                v=other[method][g]
                def cost(d,index,arm):
                    extra=build+(d['evals']+1)*lookup if index else 0.
                    return d['train_s']+d['neural_eval_s']+arm['rows'][d['evals']-1]['once_s']+extra
                ref=cost(u,False,base)
                alt=cost(v,method=='mix',other)
                res['ratios'].setdefault(g,{}).setdefault(key,[]).append(dict(seed=i,f=u['train_F']/v['train_F'],
                    seconds_ratio=ref/alt,ref_s=ref,alt_s=alt,base=u['confirm'],other=v['confirm']))
    Path(a.out).write_text(json.dumps(res,indent=2))
    print('count_only',res['count_only'],'index_s',build,'lookup_s',lookup,'bytes',res['bytes'])
    for goal,arms in res['ratios'].items():
        print(goal,{k:([round(j['f'],3) for j in v],[round(j['seconds_ratio'],3) for j in v]) for k,v in arms.items()})
if __name__=='__main__':main()
```

</details>

# 8　算力、吞吐、显存、带宽与成本

本章数字均为〔算〕，以 `python budget.py` 重算，对应 evidence/budget.json。硬件规格见 H1–H3。输入假设、V、batch、MFU 或层数一变，表内结果全部重算。**CM 折扣固定为 1.00**。

## 8.1　统一 FLOPs 约定

- 一次乘加算 2 FLOPs。粗略密集估计 F₀≈6N·Dtok，N 为总参，Dtok 为合同 token。该式把输入查表也当作矩阵计算，尚未显式计入长上下文注意力。
- 本表按主要训练矩阵计费。令 M=L(2D²+2DKH+3DF)+VD，只含层投影与输出头，去掉输入 embedding 和 norm。因果注意力每头每层有效配对 T(T+1)/2，QK 与 AV 两次乘加，前反向约 3 倍。因此 **f=6M+6LD(T+1) FLOPs/token**。若内核实际算完整方阵，注意力项用 12LDT 作上界情景。
- 更新数 S=ceil(Dtok/U)，总有效矩阵工作量 W=fSU。MFU=W/(Twall×Gpus×Ppeak)。这里的 MFU 只计有效矩阵工作，重算、优化器、通信、元素算子等进入分母，不再另乘一次重算折损。卡时 H=W/(Ppeak×MFU×3,600)。稳态 token/s=Gpus×Ppeak×MFU/f。
- 计划利用时间取 90%，预留评估、存取和故障，收费时长 H/0.90。若实测 MFU 已含这些开销，去掉该预留。云单价假设 3 USD/GPU-h，不是外部报价。单卡电量按整机 0.45 kW 与 0.60 元/kWh，排除购置、网络、折旧与制冷。不同币种不相加。

| 档位 | 6N·Dtok FLOPs | f FLOPs/token | W FLOPs | 超出整步 token | 净 GPU-h | 净历时 | 含预留的成本情景 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3090 1B 试跑 | 2.0123×10¹⁷ | 5,788,360,704 | 1.8967×10¹⁷ | 0 | 3.71 | 3.71 h | 4.12 h，1.86 kWh，约 1.11 元 |
| 3090 1B 100B | 6.1409×10²⁰ | 5,788,360,704 | 5.7884×10²⁰ | 71,680 | 11,323.09 | 471.80 日 | 524.22 日，5,662 kWh，约 3,397 元 |
| 8 卡 1B 100B | 6.1409×10²⁰ | 6,241,345,536 | 6.2414×10²⁰ | 595,968 | 584.33 | 3.04 日 | 649.26 GPU-h，约 1,948 USD |
| 64 卡 7B 1T | 4.2079×10²² | 43,688,656,896 | 4.3689×10²² | 1,765,376 | 68,170.76 | 44.38 日 | 75,745.29 GPU-h，约 227,236 USD |
| 512 卡 70B 1.4T | 5.8402×10²³ | 430,037,532,672 | 6.0205×10²³ | 4,149,248 | 483,135.39 | 39.32 日 | 536,817.10 GPU-h，约 1,610,451 USD |

**抽查一行**　3090 的 1B 有 M=889,192,448，T=2,048 时 6M=5,335,154,688，注意力项=453,206,016，相加 5,788,360,704。71×10¹²×0.20 除以 f 得 2,453.20 token/s；整步 262,144 token 约 106.86 s。持续 MFU 仅 0.10 时净日数翻倍到约 944 日，达到 0.30 则约 315 日。这是情景敏感性，没有在用户设备上测得持续频率。

## 8.2　资源分解与带宽约束

| 档位 | 平均 16N/卡数下界 GiB | 层边界激活示意 GiB | 单代模型与矩 GB | 关键带宽与预期瓶颈 |
|---|---:|---:|---:|---|
| 3090 两配置 | 15.251 | 0.297 | 12.282 | 每步 Adam 单次读取 P/G/m/v 并回写 P/m/v 至少 28N≈28.66 GB，936 GB/s 的理想下限约 30.6 ms。反复读权重、重算和小 micro 更可能主导 |
| 1B FSDP2 | 1.906 | 0.594 | 12.282 | 2 次 BF16 AG + 1 次 FP32 RS，按相同传输 dtype、一次 micro 每参数各走一次估 7.16 GB/卡，累积约 114.63 GB/步 |
| 7B FSDP2 | 1.633 | 1.031 | 84.158 | 每 micro 约 55.23 GB/卡，8 micro 共 441.83 GB/步。跨机暴露很可能首要受限 |
| 70B TP/PP/DP | 2.023 | 0.688 | 834.313 | 下界假设所有状态可均分，实际 1F1B 有多份在途激活、端点不均与 DP 复制。节点内 TP 预算见第 5 章 |

表中 1B/7B 的边界取 BF16，单卡取 FP32。70B 激活是**一个 micro、一个 stage**。起始 stage 按最多 8 个在途批估算约 5.50 GiB 边界，另加重放工作集。70B 若 TP×PP 切分后 DP8 仅分片 FP32 master 与两矩，BF16 参数+梯度仍复制，静态均值约 (4+12/8)N/64≈5.56 GiB；FP32 梯度则约 7.59 GiB。全复制这 16 B 状态约 16.19 GiB/卡。70B 实际配置需以 Megatron 对应实现复测。

FSDP 交通量用 ring 单向发送量估计 (2×2+4)N(P−1)/P。实际 bucket 可能改变通信精度，根组重算可能引入额外 gather，必须用 trace 修正。若 7B 所有 441.83 GB 都经每卡 40 GB/s 的外部瓶颈，则仅传输约 11.05 s，已经慢于表中 8.04 s/步，**该互联情景下本预算不可达**。分层 collective、节点内分片与跨节点复制需要逐一比较。在 8.04 s 内消化这些字节至少需 54.94 GB/s 有效总路径带宽，不能直接把 NVLink 标称带宽视作跨机带宽。

## 8.3　T15 回填与预算否决

| 编号、资源 | 目标值〔设〕 | 实测后回填 | 验收方法与否决 |
|---|---|---|---|
| P1　本机试跑 | MFU .20，2,453 token/s，13.36 s/步 | ___ | 略去前 20 步，至少 80 有效更新，三次中位。低于吞吐预算 80%、显存余量不足或节流即重算，禁止扩量 |
| P1　本机 100B | 2,453 token/s，106.86 s/步，净 11,323 GPU-h | ___ | 正式 batch 重新做 100 步，不拿试跑速度替代；卡时投影偏差超过 20% 退回 |
| P2　8 卡 1B | MFU .30，380,303 token/s，2.76 s/步 | ___ | 记录全 rank 最慢墙钟，扣除故障重放，按第 5 章验证。偏差 >20% 停扩 |
| P2　64 卡 7B | MFU .18，260,783 token/s，8.04 s/步 | ___ | 先测跨机可持续带宽，若通信下界已超步时直接拒绝目标 |
| P2　512 卡 70B | MFU .35，412,124 token/s，10.18 s/步 | ___ | 要求真实 TP/PP 调度和逐组 trace。未实现不放行 |
| P3　存储与稳定性 | 稳态评估、快照与故障合计时间占比 ≤10%，至少双代可恢复 | ___ | 台账分开统计重放、检查点、等待数据和验证秒数，超额按实测放大 H |
| P4　固定能力折扣 | 正式预算默认 1.00× | ___ | 只在 M6 与 Q1 同时过、真实场景 TCO 有记录后重做预算；吞吐快不能单独抵扣 token 数 |

# 9　实验、消融与 CM 实证

## 9.1　T1、T3、T12 的实测与失败项

〔测〕两次从零独立启动，Linux x86_64，EPYC 9V74，共享计算环境，torch 2.8.0+cpu，seed=20261220。cfg/cpu.json，816,000 参数，T=128，micro=8，累积 2，峰值 LR=.0015。测试自始至终没有加载预训练权重。A、B 都带 --probe 每 20 步另存一次模型，100 步一次正式验证与断点。此夹具不代表正式方案。运行命令在 6.3，单命令在 7.2。

[逐步训练与验证日志](evidence/traces/A.jsonl)

| 量 | 目标值或预先记录的预测区间 | 实测后回填 A / B | 验收方法与裁决 |
|---|---|---|---|
| step 0 | 尚无 20 个更新，移动均值不存在 | 固定验证 NLL 6.946577，两次相同 | 不补零、不复制首点。初始 PPL 1,039.585，与 V=1,024 随机尺度接近 |
| 步 1–20 | 预测均值 5.4–7.6 | 6.705182 / 6.705182，单步范围 6.364740–6.954163 | 取训练日志最初 20 个已提交更新。首个训练样本批 NLL=6.954163 |
| 步 81–100 | 预测均值 4.4–6.1；硬上限 0.85×首窗=5.699405 | 4.768424 / 4.768424，单步范围 4.660901–4.872712 | 比值 0.711155，降 28.88%。第 100 步单点 4.739218、验证 4.703290。T1 成立 |
| 末 100 步 | 两次相对差 ≤1% | 3.468813 / 3.468813，差 0% | 每一步 loss 也完全相等，主运行无 spike 事件。T3 仅限本机 CPU |
| 第 1,000 步 | 末训练 NLL 预测区间 4.2–5.8 | 单点 3.341635，末 20 均值 3.429466 | **预测区间失准**。实测低于区间，保留原预测。正式质量不能据此判定 |
| 验证集 | 终点低于起点 | 两次 NLL 3.572929，PPL 35.620758 | 16,384 个目标，首段固定窗口，无梯度 |
| 含评估/保存吞吐 | CPU 预测 28,000 token/s，容差 ±40% | 17,172 / 16,326 token/s，偏差 −38.67% / −41.69% | A 在容差内，B 低于 16,800 下限。**预算复现未全过** |
| 仅训练更新吞吐 | 同一预测作参考 | 17,691 / 16,810 token/s，偏差 −36.82% / −39.96% | 不把这个较高数字移作上一行的实测 |
| 墙钟、主存与显存 | RSS 参考上限 950 MiB，GPU 需 M1 | 119.261 / 125.441 s，最大采样 RSS 370.76 / 370.98 MiB，GPU ___ | 本环境无 CUDA，allocated/reserved 原值 null。不能填 0 MiB |

protocol.json 在首轮启动前写入本地，摘要见 evidence/protocol.sha256。不具有独立时间戳认证。速度预测的偏差可能来自并发竞争、内存访问、核启动和采样开销。两次净更新耗时相差约 6 秒，大于各自含评估与保存的额外约 3.5 秒，不足以只归因于快照。最小修复是固定独占 CPU、同样保留 --probe，重复三次取中位与极差，重新冻结时间预测。禁止删掉 B 或把修正后预测倒填本轮。

从 evidence/traces/A.jsonl 取原记录的部分字段，数字保留原值，完整记录以原文件为准。

```json
{"event":"eval","step":0,"val":6.946576863527298,"ppl":1039.5849890744307}
{"event":"train","step":100,"cursor":100,"loss":4.739218235015869}
{"event":"train","step":1000,"cursor":1000,"loss":3.341635227203369}
{"event":"eval","step":1000,"val":3.572928547859192,"ppl":35.62075764537476}
```

## 9.2　CM 的能力边界、正交对照与联合试验

**操作定义**　给定固定任务、能力门槛 q 与计费场景，CM(q)=达到 q 的基线成本/达到 q 的候选成本。双臂都必须达到 q。未达到记右删失，不给虚构无穷倍。分别报训练矩阵 FLOPs 比、实测时间比和包含共同预处理的情景比。训练总成本应包含选材、分词、建索引、调参、学习、周期验证和实际服务请求。下面的实测是**固定配方的单次达到目标成本**，不含研究开发期间选择方法和阈值的成本。未做能源、商业报价或下游通用能力验证。

**能力判定**　固定同一 1,024 词表。只对留出书第 12 号首尾各 16,384 个目标位置做 teacher forcing，每 128 个输入重置上下文，两个窗口相互不重叠。每 20 步观测，两窗 PPL 都不高于 q 且连续两次成立，以第二次确认步计费。所有训练臂都采用完整 1,000 步的 LR 时间轴，提前结束不改变步长。批次和数据排列按配对 seed 固定。没有读取验证目标来更新索引或参数。

**计数算法**　从 train.bin 全流建立 unigram、bigram、trigram 计数，跨段序列保留显式 BOS/EOS。令 c(h,w) 为上下文 h 后 w 的出现次数，Nₕ=Σc，Tₕ=max(1,不同后继数)。一元分布 (c(w)+0.1)/(N+0.1V)。递推 p(w∣h)=[c(h,w)+Tₕ p(w∣suffix(h))]/(Nₕ+Tₕ)。每行第一个预测只用一阶历史，后续最多看两个已知输入。最终 p=0.5p神经+0.5p计数。查询已知标签是计算 log likelihood，分母使用所有可能后继，不能把此路径当作自由生成服务。cm.py 另外对三组历史枚举全词表检查归一化。计数表在训练前看完整个训练文件，基线前期只经梯度看过部分数据。这是系统的数据访问优势，禁止解读为相同曝光下的学习算法提升。

| 初始消融，seed 尾数 20/21/22 | 参数与附加状态 | 原定 q=180 的确认步 | 探索性 q=37 的确认步 | 结论 |
|---|---|---|---|---|
| 原始 Dense | 816,000，4,401,408 训练矩阵 FLOPs/token | 100 / 80 / 80 | 860 / 820 / 940 | 分母基线 |
| 紧凑 Dense | 399,840，1,954,944 FLOPs/token | 100 / 100 / 100 | 三次均未到 | 只缩模型不能通过严格门槛。1,000 步首窗 38.94 / 38.95 / 39.53 |
| 原始 Dense+计数 | 同原始加计数表 | 40 / 40 / 40 | 300 / 280 / 260 | 索引具有独立收益，单看训练步会漏算索引成本 |
| 紧凑 Dense+计数 | 同紧凑加计数表 | 40 / 40 / 40 | 320 / 320 / 300 | 单步算量更小，确认步未必更少。联合测量决定结果 |
| 仅计数 | 无神经参数，固定索引 | 无需训练即达，两个窗口 39.110727 / 33.516733 | 首窗未到 | 原定 q=180 过宽，不能证明模型与检索互补 |

**防止事后挑数**　事先网格为 256、220、200、180、160、140、120、100。首轮看到计数对照后追加更严格网格，37 是探索性门槛。先固定 confirm.py 的两臂、两窗、阈值和计时规则，再用 20261223、24、25 三个新种子复跑；仍用同一本书，因此是**新种子重复，非独立语料确认**。先并发再串行，串行按基线先、候选先、基线先切换。以下以串行结果为准，保留并发中位 4.40×。不声称统计显著或泛化到其他语言。

[串行配对证据](evidence/serial/) · [全消融读数](evidence/cm.json)

| 串行配对 seed | 确认步，原始→联合 | 最终两窗 PPL，原始→联合 | 含启动、建表、定期评测、另一次评分的墙钟 | 墙钟比 | 训练矩阵 FLOPs 比 | 双方各加 7.314 s 预处理的比值 |
|---|---|---|---:|---:|---:|---:|
| 20261223 | 860→320 | 36.55 / 32.19 → 36.52 / 32.39 | 116.16→25.75 s | 4.510× | 6.051× | 3.734× |
| 20261224 | 900→320 | 36.92 / 31.99 → 36.11 / 32.32 | 112.29→26.13 s | 4.298× | 6.332× | 3.577× |
| 20261225 | 900→320 | 36.69 / 32.22 → 36.67 / 32.55 | 121.68→23.35 s | 5.212× | 6.332× | 4.207× |

〔算〕第二行训练矩阵量为 (900×2,048×4,401,408)/(320×2,048×1,954,944)=6.33213。实际墙钟用每个新 Python 进程从创建到退出计时，含加载、每 20 步的两窗判定、候选表构建和一次额外 32,768 位置评分，未含数据下载与 checkpoint 落盘。预处理 7.313838 s 来自另一次使用本地原文重新训练词表与打包，加入两侧是敏感性计算。三次串行建表耗时 0.199 / 0.164 / 0.214 秒，额外候选评分 0.223 / 0.265 / 0.243 秒。索引驻留数组约 36,057,504 B，稀疏等价实现约 15,626,752 B，首窗最大概率差 0。该数组大小不等于进程峰值。稀疏版上限为 400 万输入 ID，未用它替换已测 CM 的计时实现。

**反例与部署条件**　q=36 的原始模型在初始三种子里只有两次达到，不能把两个成功种子的比值报成三种子结果。q=37 的紧凑单臂失败，也不能把“紧凑×检索”两个理论倍率相乘。追加服务量 R 时统一使用 C=C准备+C训练+C周期验证+C索引+R·C单次服务+C治理。若候选单次服务比基线更贵，收支平衡点 R*=(基线固定成本−候选固定成本)/(候选服务单价−基线服务单价)。必须用真实生成请求重测；已知目标 ID 的打分不能替代解码。数据审查、索引更新、授权撤销和研发搜索未计入上述秒数。M6 未验，外部版本默认去掉索引并重新评测。

```bash
python train.py --config cfg/compact0.json --out runs/compact0 --probe
python train.py --config cfg/compact1.json --out runs/compact1 --probe
python train.py --config cfg/compact2.json --out runs/compact2 --probe
python train.py --config cfg/base1.json --out runs/base1 --probe
python train.py --config cfg/base2.json --out runs/base2 --probe
python cm.py --out runs/recomputed-cm.json
python sparse.py --compare
python serial.py
```

先执行第 6 章生成 runs/A。serial.py 独立重训，不需先跑 cm.py，写入 evidence/serial，请在工作副本执行。若要重做并发配对，三个终端分别执行 python confirm.py 0、1、2，各自保存编号文件。elapsed 和 wall_s 与硬件负载有关，不要求逐位复现计时。

### 在 3090 上复核同一 CM 门槛

完成第 7 章 local.py 后在根目录运行以下命令。三种子两臂使用同一张可见设备，按子进程串行，包含 CUDA 同步、CPU 侧查表、概率回传、定期评测和额外一次评分。每一对独立写 JSON。任一臂未达标则不给总体倍数。该路径测试短上下文的固定书籍，不能替代 M6 的独立语料和正式模型测试。使用 --pairs 1 只能做可执行性检查。请保存 nvidia-smi 与配置版本。

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
.\.venv\Scripts\python.exe device_cm.py --device cuda --out cm-3090
Get-Content .\cm-3090\summary.json
```

〔测〕本轮另以 `python device_cm.py --device cpu --pairs 1 --out runs/device-cpu` 检查同一程序的 CPU 路径。seed 20261223 再次在 860 与 320 步确认，110.674 s 与 24.374 s，见 evidence/device-pair.json。该额外单对不计入三种子中位数，也没有验证 GPU。

| 目标值〔设〕 | 实测后回填 | 验收方法 |
|---|---|---|
| 同书两窗 q≤37 连续两次，3 对均达标，单对墙钟比 ≥2× | 3090 ___ | 查三份 pair JSON 中实际设备、两臂 step、逐窗 PPL、wall_s 与峰值。若小矩阵被启动开销淹没，保留低于 2× 的结果 |

## 9.3　T14 三因素 ±50% 的真实配对实验

〔测〕每臂 307,200 token，三种子 20261220–22，CPU 单训练线程。参考峰值 0.0015、WD=0.1、每次 2,048 token。每次只改一个因素，warmup 按预算 8% 等比缩放。比较最后一次 eval 的 PPL。每个种子先计算 100×(PPL臂/PPL基线−1)，再对三者求算术均值和样本标准差，单位为百分点。以下估计由实测得到，未假造试验前方向。不能把这 150 步定义的敏感性外推为完整预训练的末端效应。

| 单因素 | 实际值 | 更新数 / warmup | 末 PPL 三次均值 | 配对变化均值 ± SD | 裁决 |
|---|---:|---:|---:|---:|---|
| 基线 | 0.0015，2,048，0.10 | 150 / 12 | 102.052 | 0 | 比较原点 |
| LR −50% | 0.00075 | 150 / 12 | 148.493 | +45.51 ±0.93 | 短预算退化 |
| LR +50% | 0.00225 | 150 / 12 | 91.742 | −10.10 ±0.92 | 保留独立长程对照，不追溯替换基线 |
| batch −50% | 1,024 token | 300 / 24 | 77.890 | −23.67 ±1.28 | 更新数也翻倍，未证明单位时间更优 |
| batch +50% | 3,072 token | 100 / 8 | 132.086 | +29.43 ±2.54 | 短程步数不足，不能推导大批必然退化 |
| WD −50% | 0.05 | 150 / 12 | 101.519 | −0.52 ±0.42 | 绝对效应不足 1%，保持默认 |
| WD +50% | 0.15 | 150 / 12 | 102.633 | +0.57 ±0.52 | 同上 |

```bash
python sweep.py --seed-index 0
python sweep.py --seed-index 1
python sweep.py --seed-index 2
python sweep.py --report
```

这些脚本写 `cfg/sw-*`、`runs/sw-*` 与 evidence/sensitivity.json。复算原记录可直接执行 audit.py。正式 1B 在总 token 不变的独立试验中复用相同比例，batch 以 1B 集群 G=8/16/24、7B 的 G=4/8/12 实现，W 按 warmup token 校准。正式末端变化估计标为未知，见表 Q4。

## 9.4　实验矩阵、失败阈值与回填

| 编号与隔离变量 | 基线与对照 | 目标值 | 实测后回填 | 验收方法与失败处理 |
|---|---|---|---|---|
| Q1 能力 | 相同词表和预算的 Dense；候选不可接触盲测集 | 各关键域 PPL 不劣于基线 2% 以上，下游准确率差不低于 −1 个百分点，且中英文各域终点优于起点 | ___ | 冻结授权盲测，中英文阅读、基础算术、代码续写。选择题以选项条件对数似然按长度归一，冻结选项重排和模板。数学用标准化短答案精确匹配，代码只评分不执行。三种子，按文档配对 bootstrap 10,000 次，95% 区间跨失败线即不放行 |
| Q2 数值与内核 | 全量 CE、math SDPA 对照重算/融合，逐项打开 | FP32 最大梯度差 <10⁻⁵；BF16 相对 L2 差 ≤1%，吞吐改善 ≥5% 才换内核 | CPU 重算 1.49×10⁻⁸；融合 ___ | 固定输入形状和权重，比较 CE 与每层梯度，吞吐取三次稳态中位 |
| Q3 稳定性 | 纯净基线与异常注入 | 正常批误跳 ≤0.1%，无连续 3 次未处理异常，无法恢复时必须退出 | CPU 主运行 0/1,000；真实 GPU ___ | 事件逐一回放并查丢失样本的域分布，超阈停训 |
| Q4 敏感性 | 7 臂、3 种子，一次只改一项 | 同环境重复末 PPL 差 ≤1%，正式效果的配对 95% 区间需与零分离才改默认 | 夹具 21 次见上；整矩阵二次独立复跑 ___，正式 ___ | 小样本只给估计与 SD，禁用单个最优 seed。另做同墙钟与同更新数对照 |
| Q5 架构 | K=A、K=当前、K=1，等 token 与等卡时分表 | 同 Q1，速度或成本至少改善 5% | ___ | 不同时改词表、模型宽度和优化器。若内容质量显著损失，恢复默认 |
| Q6 数据和 CM | 只变筛选、只变模型、只变索引、两者同时、计数独立 | 等能力成本至少 2×，每个种子达标，去污染复测 | 三新种子 CPU 达 M5，正式 ___ | 盲测、硬件、服务请求体量独立冻结；移除索引重新评分，任一关键项失败撤销倍数 |

# 10　数据、滥用、CM 扩散与发布审查

**默认发布结论为冻结模型与索引。** 此处 CM 专指 Compute Multiplier。范围涵盖算力门槛下降、可复制配方扩散、权重与检索库结合带来的能力变化。公开工程只包含通用训练代码、小规模评估方法、配方和不含书籍原文的数值证据。不是生产模型获批的凭据。G1、G2 只提供风险分类和 PII 控制背景，以下为项目工程要求，不构成法律意见。

## 入库前、训练中与发布前

| 关口与责任角色 | 默认控制、定量理由 | 目标值 | 实测后回填 | 验收方法、失败模式和最小修复 |
|---|---|---|---|---|
| G1 数据负责人 | 原始来源、抓取日期、地域、许可版本、训练/检索/再分发范围、删除键分别记账 | 训练和索引均须 100% 有对应授权项，未决 0 | 合成缺字段已拒，真实账本 ___ | 将 source_id 与许可主表反连接。无权、失效、用途不符即移除整来源并重建。合同疑义转人工 |
| G2 隐私负责人 | 规范化、分库去重、PII 规则与实体识别、秘密扫描，原文与审查库分权 | 高风险残留 0，分域各抽 1,000 条，合成测试集召回 ≥99% | 邮箱过滤反例已测；实体、秘密和分域抽检 ___ | 正则只覆盖窄子集。不能仅靠连续数字识别所有 PII。隔离高风险原件、限制访问，匿名化后重审 |
| G3 评测负责人 | 整段 hash、来源隔离、13 词、中文 32 字符、连续 50 BPE。近似去重以 5-gram、128 个 MinHash、32 组×4 行出候选，再算 EditSim | 已知保留集与索引的确认命中 0；相似度 >.8 的候选全审 | 合成负例移除 5 条，最终哈希一致；正式跨片 MinHash ___ | 仅硬匹配不足以排除改写与翻译。清除被污染样本，重建 tokenizer、训练流、索引和评测快照 |
| G4 模型安全负责人 | 对原模型、加入检索、压缩组合分别验证记忆、私密内容复现、检索越权、偏见和滥用 | 每类每个版本至少 200 个经审查用例，严重泄露或越权 0 | ___ | 人工双审合成 canary 与授权样例，记录置信区间和分歧。发生一起高严重度失败即停止对外提供 |
| G5 运维与审计 | 隔离索引，绑定模型/词表/政策/语料和租户。模型版本不可读其他租户索引 | 跨租户反例 100% 拒绝，撤销后在服务查询及恢复副本中命中 0 | 计数表重建玩具反例已测，服务 ___ | 查询前检查访问权，删除后重建稀疏表、热缓存、镜像和备份映射。离线旧副本默认不得恢复 |
| G6 发布委员会 | 依据危害、能力与复制成本联合裁决，冻结前复核实际可用的最低算力门槛 | 严重未决风险 0，数据、安全、工程三方签核齐全 | ___ | 工程自测不能替代独立评审。缺测试项即保留内测，撤销凭证并回退已批准版本 |

**去重和撤销实际路径**　冻结 eval→来源与权利过滤→PII 隔离→训练内与跨集合近重→训练 tokenizer→二次 50 BPE 扫描→打包→建索引。若二次扫描发现参与 tokenizer 训练的重复样本，先删再重新训练 tokenizer，直到源清单匹配。散列仅用于匹配，低熵 PII 散列仍可能可识别。敏感审计键应在隔离环境按策略加密或使用带密钥摘要，不出现在公开日志。

**权重与检索的区别**　撤销后用原始文档清单追溯受影响世代，重建索引后以同查询、同租户、旧快照三路反查。重建索引能移除条目，不能证明神经参数已经遗忘。若许可要求模型清除，对受影响 checkpoint 先隔离并从未受影响的版本重训，完成独立复核后才重开。未实现自动机器遗忘。

| 交付层级 | 可用功能和资产 | 禁止扩散的资产 | 变更触发与故障动作 |
|---|---|---|---|
| 内部研究 | 受控原生断点、优化器、授权检索、诊断日志；仅离线受控样本 | 原文、逐条命中、PII 和可逆索引不得外发 | 一旦换索引或提示模板重做 G3–G5 |
| 受控外部 API | 仅经审批模型，默认无检索。身份鉴别、最小权限、配额、异常检测和反馈通道 | 完整训练语料索引、内部调试接口、训练状态 | 发现越权、复述或严重滥用时停接口、隔离版本、保存脱敏事件证据 |
| 开放权重 | 只评估经重测的独立导出版本，随模型卡披露限制 | 禁止附送原始数据、训练日志中个人信息、未授权索引、密钥 | 公开权重难以召回。缺三方签核或风险无法缓解就不发布 |

**CM 扩散单独裁决**　降低成本后要重新评估滥用规模、频率与可获得性。记录每个可发布组合的最低设备、一次训练和服务边际成本、危险能力评测、隐私泄露面与可撤回性。外部若去掉计数表，必须用纯神经模型重新报告结果。禁止将具有私有检索优势的内部成绩标在外部权重卡上。

# 11　最终选型与切换表

下表以当前可执行基线为准。〔算〕表示模型或容量差值，〔测〕给出直接记录，〔待〕表示没有收益承诺。算法变化需要重新验算预算与能力，再更新训练账本。

| 层面 | 默认 | 替代 | 量化收益或代价 | 主要风险 | 证据 | 切换条件和验证 |
|---|---|---|---|---|---|---|
| 词表 | 65,536 字节 BPE，夹具 1,024 | 32,768 或 49,152 | 1B 减半词表节省 134,217,728 参数〔算〕 | token 膨胀、中文退化 | F3、vocab.log | 按固定文本 BPB、每字节耗时和域覆盖比较，Q1 |
| Attention | 1B GQA 16/4，7B 32/8 | MHA、MQA、MLA | 前两档解码 KV 逻辑量为 MHA 的 1/4〔算〕 | 复制 KV 占用训练临时空间 | A1、A3、model.py | Q5 等卡时比较，未验证前不切换 |
| FFN | Dense SwiGLU | GELU、CoLA、MoE | 1B 有 566,231,040 个 FFN 参数，EP 通信为 0 | 深层梯度、过拟合 | A2、S3 | 只受理同等能力总成本的实际下降 |
| 位置与归一化 | RoPE 10,000、RMSNorm | 上下文扩展、LayerNorm | 无可训练位置表，1B Norm 共 75,776 参数 | 移植旋转约定、长文漂移 | A2、A4、M4 | 位置与长短验证通过后换版本 |
| 初始化与优化 | 残差输出缩放，AdamW，warmup+cosine | Muon、不同 β₂ | 每参 8 B 矩，FP32 训练状态合计 16 B | 步长跨尺度迁移 | O1、A2、Q4 | 同一调参预算的 Q1、Q3 通过再换 |
| 并行 | 单卡直跑，多卡 FSDP2 | DeepSpeed、Megatron Core | 分片理想状态按 DP 度下降，7B 每卡每步通信可达约 442 GB | 互联下界超预算 | S2、F6–F9 | P2、T5 跨卡测试后决定上线 |
| 精度与显存 | BF16+FP32，block 与 CE 重算 | 部分重算、Liger | 3090 的 CE 主张量 512→64 MiB〔算〕 | 重算抵消吞吐、梯度漂移 | F5、F10、Q2 | M1 留余量并满足 Q2 |
| 数据与风险 | 先隔离评测、后自训、再复查 | 仅整段过滤不接受 | 合成反例 5 项移除〔测〕 | 语义近重与 PII 残留 | O3、G1–G6 | 真实负例与独立人工审查全部通过 |
| CM | 单独的紧凑+计数实验 | 原始、单改模型、单加计数、纯计数 | 固定探索条件，串行时间比 4.51×〔测〕，正式抵扣 1.00 | 计数表泄漏、阈值偏置、换域无效 | C1、C2、serial、M5 | 完成 M6，重新评估撤销与分发 |
| 断点与外部格式 | 原生 safetensors+JSON，另出 HF | DCP、Megatron 格式 | CPU 121 张量相同，HF 30 权重相同〔测〕 | 拓扑变更和不可恢复的发布 | F2、F4、T5、T11 | 更换世界大小后须验证权重映射；保留训练进度需新的原生协议 |

# 12　逐项自检与红队结论

**签字范围**　✅ 只覆盖本行明确写出的已测条件或可独立核对的交付内容。只要专项要求的实机部分尚未完成，主判定就保留 ❌，局部结果不升级。未通过项按最小实验顺序闭合。绝对耗时、显存和部署能力不从小型 CPU 结果外推。

| 专项 | 判定 | 可抽查证据 | 缺口和最小修复 |
|---|---|---|---|
| T1 随机初始化 100 步 | ✅ 单节点 CPU | train.py 的 build 直接 LM(c)，evidence/traces/A.jsonl 与 S.jsonl，4.768424/6.705182=0.711155 | GPU 另见 M3。保持相同 batch 与 lr |
| T2 无代码占位 | ✅ 参考实现 | tests.py 的 AST 检查、model.py 的轴注释、train.py 的 setup/build/main，执行过 CPU 训练与恢复 | 范围限交付代码完整性，不代表所有后端已运行 |
| T3 确定性 | ✅ 同硬件 CPU | evidence/checks.json，A/B 各 1,000 步，末 100 步相对差 0，逐步最大差 0 | CUDA 与跨 rank 另做两遍，不能引用本结果 |
| T4 OOM 诊断 | ❌ 实机验证未闭合 | 5.1 八类定位，budget.json，fit.log 仅为 CPU 前向 | 真实 3090 按 monitor 采首更新、稳态、保存并记录 allocator。缺余量走降峰路径 |
| T5 断点续训 | ✅ 单进程同布局 | evidence/traces/S.jsonl、R.jsonl、checks.json、step100.index.json，101–200 步 loss 对齐，121 张量相等，恶意追加字节被检测 | 多 rank、断电、跨拓扑状态迁移未通过。真实两卡强杀一写者重做 |
| T6 自训与词表变换 | ✅ 夹具 | prepare.log、rebuild.log、vocab.log、pack.log；1,024→768→1,024。验证集先分离，五个文件哈希一致 | 正式 V=65,536、近重和授权账本未验，不能沿用夹具准入 |
| T7 异常恢复 | ✅ 人工故障路径 | fault.stdout 中 cursor 102、104、106；tests.log 的高 loss 与非有限范数测试 | 真机实际非有限、节点失联与误报分域统计待做 |
| T8 通信 | ❌ | timeline.log 明确 no GPU kernel events，local.stdout 为 Operation not permitted | 先跑单卡 profile，再双卡 NCCL 和 8 卡，按组回填 5.2，归档 trace |
| T9 来源分级 | ❌ 全量 A 运行 | 第 2 章及 anchors.json 的 12 个 Git blob，A1–A4、O1–O4、S1–S4、C1–C2 均有原文定位。F1–F5 有运行路径 | F6–F10 均为 A 未实测。逐一用固定版本验证，help 只算入口。C 不计入默认方法证据 |
| T10 70B 拓扑 | ❌ 工程实测 | 5.3 给出全部 64 节点、rank 公式、阶段、通信量和故障域。budget.py 仅 meta 计数 | 先在两个 stage 验证 TP/PP 组与断点，再部署完整 512 卡拓扑实测 |
| T11 HF 双向 | ❌ 真实跨并行度 | bridge.log，4 个 HF 分片，30 个权重逐元素相等，logits 最大差 1.91×10⁻⁶。tests.log 合成 [5,3] 反拼 | 真实 2→1→2 卡加载与比较，另测 1B BF16。禁止用权重导入声称完整断点续训 |
| T12 最小复现 | ❌ GPU 显存和预算 | CPU 1,000 步两遍、吞吐和 RSS 均有实测。B 墙钟吞吐偏差 −41.69%，GPU 字段 null | 上机跑 local.py，出具峰值显存与吞吐误差。独占 CPU 再估速度区间 |
| T13 明确不做 | ✅ 内容可核验 | 第 1 章七个排除项及重启条件，正式 JSON 和 model.py 的 Dense 架构对应 | 变更需独立实验，不能静默修改基线 |
| T14 敏感性 | ✅ 短预算试验 | sweep.py、sensitivity.json、21 个 sw-* 原始轨迹，固定 307,200 token | 此判定只覆盖夹具，正式末 PPL、整矩阵重跑容差仍为 ___ |
| T15 目标与实测分离 | ✅ 标记与核对 | protocol.json、0 章 M 表、5 章通信表、8 章 P 表、9 章 Q 表、10 章 G 表。空栏、失败及事后追加阈值均显式披露 | 只证明口径区分。新目标入表后须绑定设备、有效样本和日志 |
| CM 新增硬要求 | ✅ 限定能力实验 | evidence/cm.json 五臂控制，evidence/serial/confirm0–2.json 的新种子配对。audit.py 复算 4.510261×、6.332130×、3.733884× | 确认用相同留出书，仅测似然。不能用来推销正式卡时节省 |
| CM 正式能力与扩散 | ❌ | Q6、M6、G3–G6，未有独立语料与服务回放 | 冻结新语料、改写污染检查、相同卡和服务预算重做。无索引的外部模型单测 |

## 覆盖性与可复查性

| 核对项 | 判定 | 证据／下一步 |
|---|---|---|
| 0–12 章、正式两档和参考档、每个关键选择六要素 | ✅ 文档 | 1、3、4、5、11 章，cfg/3090-1b.json、1b.json、7b.json，70B 明确仅参考 |
| 公开来源覆盖四类各至少 3 条 | ✅ 锚点 | 架构 A1–A4，算法 O1–O4，系统 S1–S4，训练器 F1、F2、F6–F9。核验等级与实际运行分列 |
| 数据管道、模型、优化、保存、评估和恢复连通 | ✅ 单节点 CPU | evidence/launcher.log 独立入口复跑，pack.log 审查夹具，bridge.log 导入后训练 3 步 |
| 目标 GPU 真机、显存、CM 跨域、正式规模 | ❌ | 无可见 CUDA。按 M3→M1→Q1/M6→P2 顺序，保留 CPU 原数值对照 |
| 发布资格、隐私与真实故障域 | ❌ | G1–G6 需独立证据，当前不开放生产权重或索引 |

**最短抽查路线**　运行 `python audit.py`，再点开 A2 §2.3、O2 表 3 与 C1 表 2。对照 model.py 的 Attention.forward、budget.py 中的 estimate 来源 cm.py、verify.py 的 resume。任选一个 seed 打开 evidence/serial 下相应 JSON，检查两个窗口在确认步和前一观测步都不超过 37。若需要独立证明 121 个张量相同，必须按 6.3 重建本地二进制并执行 verify.py。离线 audit.py 只核对仓库记录和摘要，不会凭空重建权重。

**最终裁定**　可进入 RTX 3090 的单机验收，当前不能签署正式 1B/7B 训练通过、集群部署通过、通用能力倍增或生产发布通过。
