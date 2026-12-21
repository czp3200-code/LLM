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

## 联合优化第二轮 · 允许切分长度变化

目的为分开测量词表压缩和从头训练的可学习性。保留 balanced-mix 切分规则，单独改变词表。上一轮教师表绑定旧 ID，本轮不继承教师权重或其输出表。两个种子各训练对照与候选，复用已有 7421 对照，另三次新训练。不对并发 CPU 任务作速度排名。

### 固定容量的 MDL 近似

仅从已校验的 24000 条训练记录恢复原文。对同一边界块内至少出现 12 次的相邻词元，要求合并后为合法 UTF-8、长度不超过 32 字节。以 15 位固定码的节省减去新词条字节成本和 32 位开销排序。相同 ID 自重复时将计数折半向下取整。只收正值，最多替换 512 个训练切片未用过的词元，保护字节、一级汉字和数字串。清除被替换 ID 的历史条件计数。这个近似忽略多组重叠和真实词表序列化成本，合并分数不能直接相加。训练包仍用 U32 存储。

实际替换 152 个词元。含 BOS/EOS 的训练包从 359531 减到 356167 个 ID，验证包从 88265 减到 88230 个。完整长度样本与第一轮相同，不能再当盲测。

|领域|旧 mix|MDL|变化|
|---|---:|---:|---:|
|中文|398674|398780|+106|
|英文|385313|384652|−661|
|Python|95471|95484|+13|
|数学|133149|133117|−32|

四域等字节比率从 1.163654× 到 1.164020×，增量节省 0.0315%。目标 1.25×，实测后回填 1.164020×，用 vocab_mdl_audit.py 核对新旧文本哈希与计数。未过线。只靠短训练切片高频组合无法证明通用压缩收益。

### 训练与复现

沿用 8942464 参数、FP32 CPU、单次 100 步共 204800 token。各版本取相同原文构建训练包，但块数和排列发生变化，实际训练字节及样本可能不同。评测取 CMRC、SQuAD、数学第 33–64 条的前 512 字符，以及五个 Python 文件字符区间 [2048,4096)，与上次联合评分位置分开，共 101 条，源文件已用于长度筛选。两版本分别 24970 和 24956 个内容 token。每篇重置，每 128 个目标重新插 BOS，汇总内容 NLL 后除以 ln(2) 和原文字节数，四域等权。不能跨词表比较训练 loss 的绝对值。两个种子只检查方向一致性，不作显著性承诺。

在完成第一轮训练、下载固定样本之后运行。数据目录和新训练输出须为新路径，最后一行审计已提交证据。

```bash
python vocab_mdl.py
python train.py --config cfg/byte32-second.json --device cpu --data runs/pack-balanced-mix --out runs/lm-control2 --threads 2
python train.py --config cfg/byte32-smoke.json --device cpu --data runs/pack-mdl --out runs/lm-mdl1 --threads 2
python train.py --config cfg/byte32-second.json --device cpu --data runs/pack-mdl --out runs/lm-mdl2 --threads 2
python vocab_mdl_lengths.py runs/ref-clean >runs/mdl-full.json
python vocab_mdl_eval.py runs/ref-clean >runs/mdl-bpb.json
python vocab_mdl_audit.py
```

|种子|旧 mix 宏平均 BPB|MDL 宏平均 BPB|预测成本变化|旧版与候选末20/首20训练 loss|
|---|---:|---:|---:|---|
|7421|4.698079|4.702131|+0.0862%|0.7860 / 0.7856|
|7422|4.708862|4.738372|+0.6267%|0.7858 / 0.7877|

两次均未改善，尤其英文两次都更难预测。拒绝将本次 MDL 词表晋升为默认版。结果只否决此具体候选，无法分离切分、训练抽样顺序及初始化对应关系的各自作用。未做 GPU 或等能力耗时推断。原始文件包括 evidence/vocab32-mdl-full.json、evidence/vocab32-mdl.json 和 evidence/vocab32-traces 下的 balanced-mix、control2、mdl1、mdl2。第一组对照来自上次运行，硬件未统一。后续实验先固定原文训练块和顺序，再比较逐域单位字节预测成本。
