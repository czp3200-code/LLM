# LLM 预训练实验室 — 语料研究基线 V1.0

状态：用户认可的研究方向；配方、预算及验收阈值尚待实验，不代表实现或设计冻结。来源：2026-12-19 语料研究讨论。适用 1B、7B、70B 随机初始化预训练；1B 参与 RTX 3090 实机验收，70B 不参与单卡验收，须独立验证扩展性与成本。

## 1. 目标与边界

在知识覆盖、推理、泛化及语言能力不退化的前提下，降低达到相同能力所需的端到端计算成本。10× 为探索目标，不是已实现收益。硬件：Ryzen 5700X、DDR4 64GB、RTX 3090 24GB。初始上下文 2048，BF16，自训练 32K BPE（支持字节回退）。不提交大规模语料到 GitHub；只提交配置、清单、代码及不含敏感内容的证据。

## 2. 四级语料库

| 层级 | Token 数 | 用途 |
|---|---:|---|
| Corpus-S | 100M | 快速算法验证 |
| Corpus-M | 1B | CM 核心研究 |
| Corpus-L | 10B | 扩展验证 |
| Corpus-XL | 100B | 正式预训练基准 |

10M 用于工程冒烟；5B 可作中间实验；20B 为基础预训练参考；1T/10T 为长期研究规模而非单卡承诺。各级共享处理标准和 tokenizer，固定独立验证集。区分唯一语料 Token 与累计训练 Token。

## 3. 初始混合配方（待验证）

| 类别 | 比例 | 100B 档 | 1B 档 |
|---|---:|---:|---:|
| 英文通用 | 25% | 25B | 250M |
| 中文通用 | 20% | 20B | 200M |
| 教材教育 | 15% | 15B | 150M |
| 数学逻辑 | 10% | 10B | 100M |
| 编程技术 | 15% | 15B | 150M |
| 科学工程 | 8% | 8B | 80M |
| 百科结构化知识 | 4% | 4B | 40M |
| 可验证合成推理 | 3% | 3B | 30M |

按 tokenizer 后 Token 计量；类别重叠时指定唯一主类别，避免重复计数。配方不是最优结论。

## 4. 候选来源

以下仅为检索入口，尚未在本次整理中核验版本、许可证、可用性或规模。

- FineWeb-Edu: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- DCLM: https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0
- Dolma: https://huggingface.co/datasets/allenai/dolma
- FineMath: https://huggingface.co/datasets/HuggingFaceTB/finemath
- OpenWebMath: https://huggingface.co/datasets/open-web-math/open-web-math
- Stack-Edu: https://huggingface.co/datasets/HuggingFaceTB/stack-edu
- Cosmopedia: https://huggingface.co/datasets/HuggingFaceTB/cosmopedia
- FineWeb-2: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- Wikipedia: https://dumps.wikimedia.org/
- DataDecide（研究对照）: https://github.com/allenai/DataDecide

参考研究的训练规模及混合比例须回到原论文核验后方可作为正式依据。

## 5. 质量门禁与处理管线

原始语料 → 来源与许可审查 → UTF-8/语言/乱码/质量过滤 → PII 与密钥清除 → 文档精确及近似去重（含跨来源） → 评测污染检测 → 文档级隔离 → 自训 tokenizer → 分片及清单 → 固定种子采样 → 训练及能力反馈。

每个来源必须记录版本、许可证、获取日期、处理配置、文档及 Token 数、领域、长度、重复率、SHA-256。已知评测重叠剔除，近重复不得跨训练/验证集合。数学及代码执行可行的正确性检查；合成数据保留生成来源与验证结果。质量过滤不得无证据地删除长尾知识。隐私与许可风险未解决的来源不得进入正式训练。任何门禁未验证均标记未通过。

## 6. 语料 CM 研究

| ID | 候选方法 | 研究目标 |
|---|---|---|
| CM-D01 | 高质量筛选 | 减少低价值训练 |
| CM-D02 | 语义冗余消除 | 减少重复学习 |
| CM-D03 | 知识密度优化 | 提高单位 Token 价值 |
| CM-D04 | 动态课程学习 | 改善学习顺序 |
| CM-D05 | 自适应采样 | 学习尚未掌握内容 |
| CM-D06 | 可验证合成语料 | 提高数学、代码、推理质量 |
| CM-D07 | Tokenizer 压缩 | 降低同等信息编码长度 |
| CM-D08 | 训练数据再利用 | 检索与参数知识协作 |

全部为候选，须逐项消融及组合验证。D07 跨 tokenizer 比较使用相同原文及 bits-per-byte 等可比指标，不直接比较不同词表的 PPL。D08 分开报告裸模型与检索增强能力，计入索引、存储及推理成本。

现有探索性 CM：README 记载 816,000 参数 CPU 夹具训练证据，以及紧凑模型与固定训练集三元计数的 teacher-forced 评分实验。讨论中记录基线 860–900 步、组合 320 步、矩阵 FLOPs 估算比 6.33×、墙钟中位比 4.51×、计入共同预处理 3.73×；门槛 PPL≤37 为探索后选定。此处转录历史报告，未重新运行实验；不得外推至裸模型、1B/7B/70B 或生成能力。

## 7. 对照实验

同架构、随机初始化、固定 tokenizer、独立评测、匹配计算预算与多个种子；预注册能力门槛，记录完整学习曲线及不确定性。

| 组 | 语料策略 | 训练预算 |
|---|---|---:|
| A | 普通清洗基线 | 1B |
| B | 高质量筛选 | 1B |
| C | 高质量+语义去重 | 1B |
| D | 高质量+动态课程 | 1B |
| E | 高质量+知识密度 | 1B |
| F | 高质量+自适应采样 | 1B |
| G | 有效 CM 组合 | 1B |
| H | 有效 CM 组合 | 500M |
| I | 有效 CM 组合 | 250M |
| J | 有效 CM 组合 | 100M |

单位为累计训练 Tokens。先在 S 档筛选，再进入 M/L 档。相同能力门槛下计算 CM=基线总成本/候选总成本，分别报告 FLOPs、墙钟、能耗、存储、数据处理、合成、索引、训练及推理成本；共享预处理明确摊销口径。不得直接相乘各项收益。评测包含中英文、数学、代码、科学知识、长尾及泛化；能力退化或无法复现则不得宣称倍增成功。70B 额外核算分布式通信、数据吞吐、故障恢复和扩展效率；单卡实验不构成 70B 验收。

## 8. 存储与预算

32K 词表采用 uint16 时，100M/1B/10B/100B Token 分别约 200MB/2GB/20GB/200GB（十进制），不含原文、索引、元数据、缓存、检查点。建议 2–4TB NVMe，分片流式处理。

1B 稠密模型近似 C=6ND。假设持续有效算力 20–40 TFLOP/s，100M 约 4.2–8.3 小时，1B 约 42–83 小时，5B 约 8.7–17.4 天，20B 约 35–69 天，100B 约 174–347 天。均为估算，不含额外开销；实测后回填，不能使用历史 CM 倍数直接折减预算。

## 9. 后续目录规划

- CORPUS_REQUIREMENTS.md：质量与安全门禁
- CORPUS_SOURCES.md：来源、版本、许可
- CORPUS_CM.md：CM 研究账本
- CORPUS_EXPERIMENTS.md：实验及验收
- configs/、pipeline/、manifests/、evidence/：配置、处理、清单、证据
- datasets/corpus-s、corpus-m、corpus-l、corpus-xl：本地数据（不提交大规模语料）

本次只固化此 Markdown 基线，不创建空目录、不下载数据、不修改训练器、不宣布实验通过。后续拆分文件时保留本基线的可追溯性。
