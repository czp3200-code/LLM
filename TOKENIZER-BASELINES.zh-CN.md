# 高压缩分词器研究｜公开基准与资料审计

2026-12-21 · 阶段 P0 · 只收集、核查和测量已有分词器。未启动候选词表训练或模型训练。正式 CM 仍按 1.00×。

## 1　现有词表离公开基准有多远

**实测**　现有 1,024 词表在中文、英文、Python、数学开发样本上，分别使用各领域最少 token 数的 4.760、2.756、2.980、2.202 倍。它是英文缩比实验的词表。不同词表规模、训练语料和语言覆盖同时变化，不能把差距全部归因于算法。每列最优来自不同系统，不存在一个同时实现四列最优的单一分词器。

| 分词器 | 基础词表或普通编码数 | 中文 | 英文 | Python | 数学题及解答 | 额外往返失败数 / 11 |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/tree/main) | 248,044 | **24,313** | 26,168 | 53,533 | 182,474 | 2 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/main) | 151,643 | 26,908 | 26,255 | 49,979 | 179,500 | 2 |
| [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main) | 128,000 | 24,689 | 25,695 | 52,602 | 156,427 | 0 |
| [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/main) | 128,000 | 24,689 | 25,695 | 52,602 | 156,427 | 0 |
| [o200k_base](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken) | 199,998 | 32,320 | 25,536 | 49,979 | 155,380 | 0 |
| [cl100k_base](https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken) | 100,256 | 48,759 | 25,801 | 49,585 | 156,321 | 0 |
| [SuperBPE 128K](https://huggingface.co/alisawuffles/superbpe-tokenizer-128k) | 128,000 | 51,987 | **18,847** | **49,210** | **126,456** | 0 |
| 本项目旧版 | 1,024 | 115,739 | 51,947 | 146,638 | 278,518 | 0 |

上表中四域单位均为 token，越少越好。Hugging Face 读取 model 基础条目数，不额外计 added_tokens。tiktoken 用普通 mergeable ranks 数。表中数值不等于模型实际投影宽度。两个 DeepSeek 工件哈希不同，四列总数一致无法证明所有输入都相同。采用 tokenizer.json 原始规则与 tiktoken 普通文本编码，不增加 BOS、EOS 或聊天模板，不执行下载的 Python 代码。未测厂商 API 计费、模型回答质量或服务模板。

**无损性**　八套分词器在 2,999 个开发样本上均逐条还原。额外探针包含 CRLF、Tab、尾空格、全角、组合重音、数学符号、罕用汉字、emoji、空串、空字符和特殊 token 字面量。两款 Qwen 的 NFC 规则使 combining 与 accent 两项输出的 Unicode 序列发生变化。其余探针均通过。这里要求 UTF-8 字节完全相等，未测试任意非法 UTF-8 字节流。特殊字面量按普通文本处理，单独测试控制 ID 注入仍有必要。

**本地问题**　[prepare.py](prepare.py) 的 norm 会做 NFKC 和空白折叠，可能损坏代码缩进、全角符号和行尾。此处直接读取原文，不用旧清洗器。后续保留规范化副本做去重，训练和还原只用保真原文，绝不将折叠空格产生的差异计入压缩。

## 2　资料清单与隔离

[52 项下载清单](cfg/token-sources.json)包含 URL、内容 SHA-256、字节数、角色及能取得的版本。部分上游是移动分支，哈希不符立即停止。候选资料不等于已审核的训练语料。原文与第三方词表不随仓库分发。

| 用途 | 文件数 | 取样方式及限制 |
|---|---:|---|
| 外部分词器 | 7 | 四份 HF tokenizer.json、两套 OpenAI 公开编码、作者发布的 SuperBPE 128K |
| 开发 | 8 | [FLORES-200 镜像](https://huggingface.co/datasets/DGME/FLORES-200) dev 简中和英文各 997 行，去除记录分隔换行。各 117,259 和 125,290 B。按行数对齐，未人工审核翻译 |
| 开发代码与数学 | 已计入上述 8 份 | [CPython v3.12.10](https://github.com/python/cpython/tree/v3.12.10/Lib) 的 argparse、fractions、heapq、json/decoder、pathlib 整文件，225,903 B。[GSM8K](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) train 前 1,000 行取 question + LF + answer，520,155 B。仅用于开发评测，不入训练 |
| 保留评测 | 8 | FLORES devtest 两种语言、GSM8K test 和 CPython 的 functools、random、statistics、string、textwrap。只核验文件完整性，未计分。与开发集同来源，不视为域外泛化 |
| 候选资料 | 28 | [Python 中文文档](https://github.com/python/python-docs-zh-cn/tree/3.13/tutorial) 11 份、[原有 Gutenberg 英文书](books.json) 8 本、CPython 4 份、[D2L 英文数学章节](https://github.com/d2l-ai/d2l-en/tree/master/chapter_preliminaries) 5 份。需另做来源授权复核、PO 译文提取、公式与代码边界保留、跨集合去重、PII 过滤和配比锁定 |
| 实现说明 | 1 | [作者仓库](https://github.com/PythonNut/superbpe) README。已用发布词表，未跑作者训练器 |

本轮只建立四域开发参照。单一英文教材、Python 和英文学龄数学题均有偏差。正式对标还缺独立来源的现代中文长文、Rust/C++、高等数学 LaTeX、长上下文和私有无污染能力题。公开样本可能已被外部模型见过。仅靠这些结果不能认定全球领先。

## 3　论文核对与技术取舍

B 级指已核对具体图表或方法，未完整复现论文训练。实测数字全部来自第一节本地记录。

| 来源与锚点 | 核对内容 | 用于本项目的裁决 |
|---|---|---|
| B [SuperBPE](https://arxiv.org/pdf/2503.13423) 表 1、2 | 表 2 用 200K 词表，按字节匹配有效上下文，控制训练 FLOPs | 优先测两阶段跨词合并。公开 128K 文件只是外部参照，不能套用表中收益 |
| B [Boundless BPE](https://arxiv.org/pdf/2504.00178) 图 4–7 | token 频次、词表利用、Rényi 效率、每 token 字节数 | 第二条对照，解除部分边界，防止记住整行或重复模板 |
| B [Faster Superword Tokenization](https://arxiv.org/pdf/2604.05192) 表 1、Listing 1 | GPT4O 正则的七个分支及优先顺序 | 在 64 GB 主机评估预切分候选聚合，须与原算法逐条比 ID |
| B [Entropy-Driven Pre-Tokenization](https://arxiv.org/pdf/2506.15889) 表 1 | PKU 中文边界评价，2,255 句中的 30% 作测试 | 中文以字符边界熵为消融，禁止把分词 F1 当作模型质量 |
| B [Parity-Aware BPE](https://arxiv.org/pdf/2508.04796) 表 1、图 2 | 128K，30 种语言，平行句分语种评估 | 单列中英成本，防止英文改善掩盖中文退化 |
| B [Tokenization counts](https://arxiv.org/pdf/2402.14903) 图 1 | 算术加数与结果的位对齐 | 单数字、左起三位、右起三位分别测，不更改原始数字、负号或小数点 |
| B [Tokenization Is More Than Compression](https://arxiv.org/pdf/2402.18376) 表 1 | 350M 模型、10 项任务和不同切分策略 | 最短路径编码作为压缩诊断，保留最终下游任务否决权 |
| B [Scaling Laws with Vocabulary](https://arxiv.org/pdf/2407.13623) 表 1–3 | 不含词表参数 2.87B 的词表规模对照 | 等词表与等总预算两条实验分开核算 |
| B [TokEval](https://arxiv.org/pdf/2608.18062) 表 1、10、11 | 内在分词指标与多域对比 | 记录每字节开销、尾部分位、词表覆盖和全量往返 |
| B [Tokenizer Myths and Where To Find Them](https://arxiv.org/pdf/2611.04215) 图 3–4、表 1 | 选项字母与答案正文两种评分口径 | 不单独用 BPB 排名，统一模板并补充任务正确率与生成式判分 |

[OpenAI tiktoken v0.12.0](https://github.com/openai/tiktoken/blob/0.12.0/tiktoken_ext/openai_public.py) 的 cl100k_base、o200k_base 和 [HF tokenizers v0.21.4](https://github.com/huggingface/tokenizers/tree/v0.21.4/bindings/python) 用于加载，实际运行的是发行包。七套外部文件及本地记录的可执行锚点统一见第 5 节。未运行第三方预训练或修改其模型。

## 4　如何判定高压缩有效

**工程方案，待验证**　首先固定 32,768 个 ID、同一批原文和相同字节采样配方，比较标准 ByteLevel BPE、两阶段跨词合并、中文边界策略及数字切分。英语跨空格合并保留换行、缩进与文档边界。中文不能仅依赖空格。所有方案必须保留 256 个字节和固定的四个控制 ID。冻结选型后才启封独立测集。16K、64K、128K 另做宽度消融。

| 目标值 | 实测后回填 | 验收方法 |
|---|---|---|
| 中文减少 20% / 40%，英文 15% / 30%，代码 20% / 40% | ___ | 各域计算 1−候选 token 总数/同语料 32K 基线总数。数学单列并要求不增 |
| 综合 token 比 1.25× / 1.60× | ___ | 四域各占 25% 原文字节，先求加权 tokens/B，再以基线除以候选。禁用各列最佳拼出虚拟系统 |
| 字节还原差异 0，未授权控制 ID 0 | ___ | 按原始 UTF-8 比较，全样本加边界、组合字符与随机串检查 |
| 等能力净成本比大于 1，70B 继续探索 10× | ___ | 分开计入 tokenizer 构建、模型训练、输入输出层、吞吐和服务成本。70B 限结构与外部证据，不做整机训练 |

在固定文本上，bytes/token = 总 UTF-8 字节数 / 总 token 数。它不等于 BPB。模型 BPB = 总负对数似然 / (ln 2 × 总字节数)，必须实际有模型预测。不同分词器不用 PPL 直接排名。等 FLOPs 和等原文两种条件分别报告。每项下游任务预先冻结评分，报告配对误差与最差域。

**1B 预算示例**　沿用[单卡配置](cfg/cm-1b-32k.json)的 D=2,048、输入输出权重分离。若将 32,768 换成 128,000，新增 2DΔV = 390,070,272 个参数，按 16 B/参数增加约 5.81 GiB 静态占用。仅输出矩阵多 6DΔV = 1,170,210,816 FLOP/token。按[原矩阵量](evidence/cm-1b-optimizer.json)每 token 6,065,184,768 FLOP，需至少约 1.193× 的 token 数比才能抵消该项。此例固定骨干和序列长度，总参数已变，未计算实际显存峰值与重计算。不得把压缩比直接乘到 CM 账上。

## 5　验收和复跑

仓库根目录执行。首条仅核对已存数据和比例。最后一条下载原始输入、核 SHA-256、按文件角色读取开发集、重新编码并检查完整摘要。用 Python 3.12。脚本不会调用训练方法，不下载模型参数。

~~~bash
python token_reference.py --audit
python -m unittest -v token_reference_tests
python -m pip install tokenizers==0.21.4 tiktoken==0.12.0 regex==2026.12.19
python token_reference.py --download --replay
~~~

已有旧实验的 data/tokenizer.json 时可加 --local，程序先核验 [prepare.log](evidence/prepare.log) 的摘要。只有旧词表缺失且明确希望重建旧对照时，才另行按主报告准备原始英文夹具。线上文件变动时保留哈希失败，不静默替换版本。

| 项目 | 验收 | 证据 |
|---|---|---|
| 外部输入核验、从空目录重取并复算七套公开结果 | ✅ | [输入清单](cfg/token-sources.json)、[复跑脚本](token_reference.py)、[结果](evidence/token-reference.json) |
| 本地 1,024 词表直接读取并与相同原文比较 | ✅ | [结果](evidence/token-reference.json) 中 local-1024 与原始词表哈希 |
| 所有外部对照在额外探针无损 | ❌ | 两套 Qwen 的组合字符有变化，分别保留原始版和规范化诊断，正式候选要求逐字节还原 |
| 高压缩 32K 自训、模型 BPB、GPU 加速与能力 | ❌ | 尚处资料阶段，先冻结训练集合与试验配方，独立验证后才能入账 |
