# 固定 32,768 词表的压缩与预测实验

这是研发记录。正式 1B、7B、70B 训练预算中的分词器贡献保持 1.00×。下文比例均为本次样本实测或按计数复算，未外推 GPU。

## 从压缩器借什么

[cmix 的 Description](https://www.byronknoll.com/cmix.html) 和 [PAQ 技术资料](https://mattmahoney.net/dc/paq.html) 供思想参考，C 级，未跑原程序。压缩器关心编码位数，Transformer 还要付出每个位置的计算、输出投影和学习罕见组合的代价。工程实验只借用多路概率混合。没有移植算术编码器，没有向训练器喂压缩文件。

1. 第一轮在 ff4ec5bcee8b989e1dc531f43ccaffd60afe7547 冻结。28 个源文件来自 Gutenberg、Python 中文文档、CPython、D2L，英文、中文、数学、Python 训练权重依次为 1、16、15、10。去掉规范化键重复 3488 条、正则隐私命中 30 条。语种和文体偏差大。详见 evidence/vocab32-dev.json 的 index。四个控制位和全 256 个 byte 保底。以 ByteLevel BPE 为基准。切分版、保留 4096 或 8192 个跨词组合的版本均测原切法和最少 token 动态规划。开发集最优为 24576 加 8192 个组合的 DP，1.0513×。保留集 FLORES devtest 双语各 1012 条、5 个独立 Python 文件、GSM8K 1319 条合计比率 1.0523×，中文反增约 0.18%。存在 4 条长度至少 40 的规范化 Python 共享行。保留集不再用于宣称新版本泛化。
2. 第二轮在 cb239e2b8260aaed7ab4f24cde6b3ed770d10c43 锁定方案。vocab_context.py 以训练频次乘字节长度减一的积估算可替换条目价值，保护单字节。han 补 3103 个缺失的 GB2312 一级汉字，balanced 再补 934 个缺失的两三位数字串。byte_vocab.py 保留换行、制表符、连续空格和数字分组边界。词表不扩容。离线双次构建索引一致。自定义 DP 不能直接换成 HF 原生 BPE，fresh 记录内 best_native 仅按名称后缀筛选，不能用来判断 HF 兼容性。
3. balanced-mix 只在最短路径并列时选择理想码长更短者。训练集固定估计 P0=(频数+0.5)/(总数+0.5×32764)，P1=(前一字节与词的计数+64P0)/(该上下文计数+64)，代价为 −log₂(0.25P0+0.75P1)，精度为百万分之一 bit。文首使用 256。分段求全局路径需要缓冲，不能承诺增量编码与全文相同。这个打分器参与选路，其自身分数有选择偏差。

## 新样本与代价

cfg/vocab32-fresh.json 锁定样本，evidence/vocab32-fresh.json 保存逐域计数与哈希。3420 条和各版本 519 个边界探针逐字节往返，无失败。未发现长度至少 40 的规范化共享行，仍可能有改写和短片段泄漏。四域各按相同 UTF-8 字节权重，倍率为两组 Σ(tokens/bytes) 的比。

|文本|记录|标准|balanced 与 mix 各自|减少|
|---|---:|---:|---:|---:|
|CMRC dev|848|528535|398674|24.57%|
|SQuAD dev|2067|428083|385313|9.99%|
|CPython|5|100910|95471|5.39%|
|PRM800K math test|500|149737|133149|11.08%|

原 DP、han、balanced 分别为 1.0702、1.1626、1.16365 倍。补汉字贡献最大。mix 的理想位数降低 0.874%，但 U16LE ID 加记录长度经 Zstd 19 仅从 1139235 降到 1134128 字节。计入各自压缩词表后从 1276858 增至 1725069 字节，直接压原文含长度仅 1114757 字节。词表只付一次，大语料须重新算摊销。淘汰 mix 的默认资格，保留对照。

在旧开发集上 balanced 中文 35327 个 token，Qwen3.5 为 24313。英文、Python、数学分别 28458、55658、164110，SuperBPE 为 18847、49210、126456。不同词表容量，仅比较长度。见 evidence/vocab32-transfer.json 与 TOKENIZER-BASELINES.zh-CN.md。未追平领先参照。

## 从随机初始化实际训练

玩具验证，不代表正式方案。CPU FP32，每组两线程，单种子 7421，8942464 参数，3 层宽 128，128×8×2 token/步，100 步，AdamW 峰值 0.003，预热 10 步，wd 0.1。相同洗牌后的 24000 条原文打包，各取 204800 token 训练，实际看到的字节不同。并发争用，不比较耗时。日志在 evidence/vocab32-traces，评分在 evidence/vocab32-bpb.json。

|版本|训练前20→末20均值|末/首|各自验证 NLL 0→100|中文 BPB|英文|Python|数学|四域均值|
|---|---|---:|---|---:|---:|---:|---:|---:|
|标准|8.3681→5.6541|0.676|10.4196→9.3008|7.7130|3.2400|3.9811|3.9496|4.7209|
|balanced|9.0340→7.1133|0.787|10.4176→9.8880|6.0026|3.3638|4.2142|4.2428|4.4558|
|mix|8.9868→7.0634|0.786|10.4195→9.7998|5.9437|3.3300|4.1567|4.2081|4.4097|

各自 token NLL 不能横比。固定开发原文 60411 UTF-8 字节，中文英文数学各取前 64 条，Python 五文件各截前 1600 字符。每 128 个目标重置 BOS，不计格式、EOS、padding。各域 BPB=内容 NLL/(ln2×原文字节数)，越低越好。mix 相比 balanced 四域均降，平均下降 1.04%，但对标准版只有中文胜出。若把所有字节合并再算，三组依次为 4.3833、4.3641、4.3232 BPB，mix 相比标准版仅降 1.37%。此开发集用过选型，不能当作独立能力证据。下一轮固定训练字节量再做多种子、独立评测，逐域防回退。保留 mix 研究线，暂不替换正式训练器的默认词表。

|目标值|实测后回填|验收方法与裁定|
|---|---|---|
|中文减少至少20%|24.57%|✅ 新样本原始计数|
|综合1.25×，挑战1.60×|1.16365×|❌ 补充训练语料，再冻结新样本重测|
|末20/首20 ≤0.85|最大0.7874|✅ 仅 CPU 玩具趋势，运行 vocab_smoke_audit.py|
|整栈等能力10×|___|❌ 逐域能力达标后计入分词、训练和重试成本，3090 未测，70B 不做单卡验收|

## 复现

Linux Bash、Python 3.12，使用干净目录。原始文本和模型不进仓库。无需联网或训练依赖即可运行 python audit.py 复算已有记录。完整重跑需访问源站。

```bash
python -m pip install tokenizers==0.21.4 tiktoken==0.12.0 regex==2026.12.19 polib==1.2.0 zstandard==0.25.0 numpy==2.3.5 psutil==7.2.2 safetensors==0.6.2
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python token_reference.py --download --replay --cache runs/ref-clean
python vocab32.py --root runs/ref-clean --out runs/v32-a
python vocab_eval.py --models runs/v32-a --root runs/ref-clean --out runs/development32.json
python vocab_eval.py --models runs/v32-a --root runs/ref-clean --freeze evidence/vocab32-dev.json --out runs/v32-held.json
python vocab_context.py --root runs/ref-clean --model runs/v32-a/phrase24.json --out runs/ctx-a
python vocab_fresh.py --root runs/ref-clean --fresh runs/ref-clean --download --standard runs/v32-a/standard.json --models runs/ctx-a --out runs/fresh-32.json
python vocab_transfer.py --root runs/ref-clean --models runs/ctx-a
for arm in standard balanced balanced-mix; do
  python vocab_pack.py --root runs/ref-clean --standard runs/v32-a/standard.json --models runs/ctx-a --arm "$arm" --out runs/pack-$arm
  python train.py --config cfg/byte32-smoke.json --device cpu --data runs/pack-$arm --out runs/lm-$arm --threads 2
done
python vocab_bpb.py --base runs --root runs/ref-clean --standard runs/v32-a/standard.json --models runs/ctx-a
python vocab_smoke_audit.py
```

## 联合优化第一轮 · 冻结模型的等长度对照

工程假设为在最少 token 路径之间引入语言模型代价可以改善可预测性。用上文 balanced-mix 第 100 步模型作为教师。只读其训练流前 32768 个 ID，每 128 个位置重置上下文。按当前 token 末字节聚合最终隐藏向量，控制位映射到组 256，每组向总体均值收缩 64 个伪样本。以输出头作用在均值向量后的负 log₂ softmax 作为下一词成本 C。它是低阶上下文近似，不等同于逐位置模型评分。对 DP 先最小化 token 数，再最小化 Σ[(1−α)×旧混合码长+α×C]。α 取 0、0.5、1，不改变 ID 映射。额外稠密表占 257×32768×4 字节，约 32.1 MiB。模型只在构表时使用，评测另计。

沿用上一轮新样本，已看过长度，未用这些文本拟合代价。中文、英文、数学各取前 32 条的前 512 字符，Python 取五文件各前 2048 字符。按每篇相同原文、相同 token 数、逐字节无损、相同 128 token 重置方式评分。除教师自评，用从未参加构表的 balanced 模型交叉评分。两者同种子同训练来源，不能等同于独立复现。仅检查固定模型对另一种编码的适应性，不能回答从头用新分词训练是否节省 FLOPs。

完成上文训练后运行以下命令。最后一行复核仓库中的固定证据。重跑产生的 checkpoint 文件哈希可能因保存元数据而不同。

```bash
python vocab_joint.py runs/ref-clean > runs/joint.json
python vocab_joint_audit.py
```

|α|改变切分的记录 / 101|总 token|教师四域平均 BPB|复核四域平均 BPB|复核按全部字节 BPB|
|---|---:|---:|---:|---:|---:|
|0|0|24248|4.645058|4.675055|5.118619|
|0.5|68|24248|4.626330|4.663777|5.110824|
|1|83|24248|4.613588|4.660306|5.108386|

实测证据在 evidence/vocab32-joint.json。α=1 相对 α=0 的复核宏平均下降 0.3155%，按全部字节下降 0.1999%。中文 6.010093→6.009537，英文 3.605748→3.596347，Python 4.143072→4.122486，数学 4.941307→4.912856。英文单域 α=0.5 更好。该结果仅作为候选筛选。单种子、短训练、开发样本重复使用，微小差异不足以确定泛化。正式预算仍记 1.00×。下一道验收为重新随机初始化训练并把教师训练、制表、编码成本一并计入，等能力 CM 实测后回填 ___。
