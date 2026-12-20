# 纯权重预训练的等质量计算成本

2026-12-21 · 本轮增量报告 · 训练器与 T1–T15 主文见 [PRETRAINING](PRETRAINING.zh-CN.md)

**边界**　实测环境为 Linux 云端 AMD EPYC 9V74，PyTorch 2.8.0+cpu，随机初始化的缩比模型，仅测固定英文预测任务。矩阵运算量来自张量尺寸和实跑步数。RTX 3090、1B、7B、70B 的正式预算全部按 1.00×。以下区分实测 PPL、秒数、工程估算和待验证收益。

**结论**　只有预先登记的次要对照 raw_vs_full 通过。两层 lean 与三层 full 都采用混合 Muon，直接读最后一步权重。三种子共 39 项 PPL 比均在预设界内，最差高 0.3771%。计入额外训练、矩阵迭代和平均更新后，估算运算量比中位数 **1.7886×**，相当于同一对照口径少算 **44.09%**。它未达到全部种子 2×，也没有通过对 AdamW 的完整比较。含研发支出的回本推算见第 3 节。

**取舍**　保留两层长训的末步权重作为单卡复跑对象，正式 AdamW 配置不变。两项平均权重主比较均失败，没有用次要对照取代它们。平均权重相对各自末步权重，在 full 的 39 项中全部改善，在 lean 仅 34 项改善。这与两者相对优势收窄一致，不能由此断言权重平均普遍有害。

## 1　第一次验证的六项比较全部被否决

原定主方案 lean 对 adam 仅按停止窗口看，估算矩阵量比为 2.461–2.586×，但 21 项质量检查中 9 项越线。最差外部面板 PPL 高 8.74%。六个对比均不报告已获倍率。不将次要对照递补为主实验。

| 候选 / 对照 | 估算矩阵量比范围 | 子进程秒数比 | 加准备秒数比 | 质量超限 / 21 | 最大 PPL 比与位置 | 成本失败项 |
|---|---:|---:|---:|---:|---|---|
| lean / adam | 2.461–2.586 | 1.835–2.030 | 1.654–1.778 | 9 | 1.08739，7332 / 30155 | 0 |
| lean / full | 2.070–2.225 | 1.596–1.735 | 1.471–1.555 | 5 | 1.05830，7332 / 30155 | 0 |
| full / adam | 1.132–1.249 | 1.141–1.170 | 1.120–1.144 | 10 | 1.08754，7333 / 30155 | 5 |
| solo / adam | 2.289–2.296 | 1.970–2.246 | 1.738–1.944 | 13 | 1.08184，7332 / 30155 | 0 |
| solo / full | 1.832–2.021 | 1.684–1.930 | 1.520–1.704 | 8 | 1.05872，7331 / center | 0 |
| solo / lean | 0.885–0.933 | 0.971–1.209 | 0.978–1.158 | 8 | 1.04442，7333 / 1228 | 6 |

成本比为对照除以候选，越大越省。PPL 为候选除以对照，越小越好。每个种子最多计一个时间失败和一个矩阵量失败。完整失败位置见[汇总](evidence/cm-bare-summary.json)。

| 种子 / 方案 | 步 | 验证头、尾 PPL | loss 1–20 → 81–100 | 子进程秒 | 估算矩阵量 TFLOP |
|---|---:|---|---|---:|---:|
| [7331-adam](evidence/cm-bare/7331-adam.json) | 860 | 36.796、32.281 | 6.6230 → 4.6841 | 119.773 | 7.7521 |
| [7331-lean](evidence/cm-bare/7331-lean.json) | 780 | 36.788、31.642 | 6.5982 → 4.4319 | 65.277 | 3.0767 |
| [7331-full](evidence/cm-bare/7331-full.json) | 640 | 35.793、31.188 | 6.4294 → 4.4063 | 105.005 | 6.8461 |
| [7331-solo](evidence/cm-bare/7331-solo.json) | 760 | 36.310、31.914 | 6.4331 → 4.3919 | 58.667 | 3.3873 |
| [7332-lean](evidence/cm-bare/7332-lean.json) | 760 | 36.245、31.678 | 6.5766 → 4.3993 | 55.527 | 2.9978 |
| [7332-solo](evidence/cm-bare/7332-solo.json) | 760 | 36.499、32.132 | 6.4647 → 4.3559 | 57.209 | 3.3873 |
| [7332-adam](evidence/cm-bare/7332-adam.json) | 860 | 36.195、31.436 | 6.6384 → 4.5897 | 112.726 | 7.7521 |
| [7332-full](evidence/cm-bare/7332-full.json) | 580 | 36.886、32.806 | 6.4344 → 4.3679 | 96.316 | 6.2043 |
| [7333-full](evidence/cm-bare/7333-full.json) | 620 | 36.801、31.530 | 6.4231 → 4.3962 | 108.249 | 6.6322 |
| [7333-adam](evidence/cm-bare/7333-adam.json) | 840 | 36.542、31.755 | 6.6159 → 4.6939 | 125.967 | 7.5718 |
| [7333-solo](evidence/cm-bare/7333-solo.json) | 740 | 36.628、31.628 | 6.4861 → 4.3781 | 56.081 | 3.2982 |
| [7333-lean](evidence/cm-bare/7333-lean.json) | 780 | 36.538、31.428 | 6.5794 → 4.4273 | 67.812 | 3.0767 |

12 个训练进程共 1028.610 秒。全部连续达标，T1 最大比值 0.70949。在第 10 份记录后执行环境重启，单调时钟归零。[边界清单](evidence/cm-bare-boundary.json)保存十份记录的原哈希，前八份保留，第三种子的四组完整重跑。原 full、adam 的 216.830 秒不参与时间比较，仍记入研发支出。两组跨重启的末百步均值相对差分别为 0、0，逐步 loss、保存的权重摘要和评分也都相同。不是同一台 3090 的重复验收。

### 开发筛选保留了什么

[40 份开发记录](evidence/cm-screen/)全部保留，种子 7330。各组结束步数不同，表中只列该组记录里最小的终点双窗较差值，不能横向解释为等算力收益。合计进程内部计时 3520.822 秒，任务有重叠，计时起点也不同，不能作为串行总耗时。

| 代码 | 记录数 | 正常训练步数 | 终点较差窗 PPL 最小值 | 决策 |
|---|---:|---:|---:|---|
| [probe](cm_screen.py) | 8 | 600 | 40.542 | 原始 AdamW 对照与滞后嵌入。保留已调过 LR 的 probe0 |
| [s](cm_screen2.py) | 6 | 1000 | 31.010 | 保留同尺寸混合优化器 s0 作强对照。符号交替不单独计功 |
| [g](cm_screen3.py) | 4 | 800 | 37.619 | 前缀软标签另有 160–300 步，计入矩阵开销。末端仍未达标 |
| [w](cm_screen4.py) | 8 | 1000 | 34.452 | 宽度和局部信息消融，不继续扩展搜索 |
| [r](cm_screen5.py) | 8 | 800 | 38.951 | 滞后通道加旋转位置，均未达标 |
| [b](cm_screen6.py) | 6 | 800 | 33.909 | 固定 b2 和 b4 检验窄两层与宽一层，未按外部成绩换组 |

## 2　这次到底测了什么

本轮把任务限制在纯参数英文下一词预测。结论只覆盖固定 tokenizer、上下文及这些窗口。上一轮有检索的数字独立保留在 [CM-TRANSFER](CM-TRANSFER.zh-CN.md)。不把检索、架构、优化器或通信的倍率相乘。

### 冻结、分组与验收

[实验前提交](https://github.com/czp3200-code/LLM/commit/679362d46efc4d28a125e74faa8f811422f6f54d) 固定了[合同](cfg/cm-bare.json)、四组超参、种子、停止条件和外部面板。开发只用 7330，验证按 7331、7332、7333 执行，组内顺序轮换。每次从随机初始化开始，种子内按相同顺序取数。CPU FP32 两线程，GQA 4 个 Q 头、2 个 KV 头，RoPE、SwiGLU、RMSNorm，词表 1,024，序列 128，micro 16，累积 1，每步 2,048 token。40 步预热，固定 1,000 步调度时域。没有按事后观察缩短调度。

| 名字 | 参数 | 层 × 宽度 / FFN | 优化器 | 峰值 LR | embedding / 输出及 norm / 隐层倍率 |
|---|---:|---|---|---:|---|
| adam | 816,000 | 3 × 128 / 352 | AdamW | 0.00225 | 1 / 1 / 1 |
| full | 816,000 | 3 × 128 / 352 | 混合 Muon | 0.004 | 3 / 1.5 / 1 |
| lean | 362,976 | 2 × 96 / 192 | 混合 Muon | 0.005 | 2 / 1 / 1.5 |
| solo | 434,560 | 1 × 128 / 320 | 混合 Muon | 0.004 | 3 / 1.5 / 1 |

[隐藏层更新](cm_spectral.py) 使用 FP32 动量 v ← 0.95v + g，方向 u = g + 0.95v。把短轴置于行，除以 Frobenius 范数加 1e−7，做五次 A=XXᵀ，X ← 3.4445X + (−4.775A + 2.0315A²)X，转回原方向并乘 0.2√max(m,n)。其余参数用 AdamW，β 为 0.9、0.95，wd=0.1。[adam](cm_bare_model.py) 对一维参数免衰减，混合组没有这个豁免。full 与 adam 同尺寸但学习率、分组和衰减也不同，因此仅支持配方层面的结论。solo 与 full 共用分组和学习率。另设[同学习率分组实验](cm_pair_train.py)隔离优化器差异。

| 目标值 | 实测后回填 | 验收方法 |
|---|---|---|
| 每 20 步检查两端各 16,384 个目标 token，连续 2 次各自 PPL ≤37，上限 1,000 步 | 见第 1 节逐次记录 | 回查最早连续命中，封顶未命中按失败处理 |
| 每个种子、每本外部书和原书中段的候选/对照 PPL ≤1.02 | 见逐组最大值 | 每个面板取 4 个窗口 NLL 的均值再取 exp。单项越界整组失败 |
| 三对的矩阵量比、子进程时间比、含准备时间比均 ≥1.20× | 见第 1 节 | 每对独立比较，主比较 lean 对 adam，强对照 lean 对 full，solo 预先指定为次要实验 |
| 强目标 2× 矩阵量与 2× 时间分列 | 见第 1 节 | 要求基础比较通过且每个种子满足对应目标。时间同时考查两种计时 |
| T1 后 20/首 20 ≤0.85，T3 末百步相对差 ≤1% | 见第 1 节 | T1 用 81–100 与 1–20 步。T3 本轮只对重复的两组计算，未重复组不计通过 |

[语料清单](cfg/cm-bare-books.json)和[清洗记录](evidence/cm-bare-panels.json)列明版本哈希、偏移及剔除数。六本外部书为《基督山伯爵》《德古拉》《罪与罚》《查拉图斯特拉如是说》《物种起源》《相对论》。每本从四段各取 4,096 个目标，共 98,304 个外部目标。训练集、开发集和此前十本评测书做规范化段落与 13 词重叠排除，无法排除语义改写。另计开发书 PG12 中段自偏移 20,480 起的 16,384 个目标。只在落盘后评这七项，不据此提前停训。三种子共享书目，不能当作 21 个独立抽样，也不能推导通用问答、中文或代码能力。

### 可移植性与成本

[复算程序](cm_clean_replay.py)另起进程，在临时目录只提供模型定义、复算脚本、任务表、验证 ID、六个面板和十二份 FP32 safetensors。检查参数键、dtype、逐面板评分摘要与 16 步贪心生成摘要。临时目录隔离输入，未实施操作系统级沙箱。仓库只发布结果与哈希，不包含原始书籍和权重。

[矩阵量](cm_bare_cost.py)按每个 token 计 6 倍线性层及输出矩阵元素总数，再加 6LD(T+1) 的理想因果注意力。每次更新为每个 m×n 隐层矩阵（m≤n）增加 5(4m²n+2m³)。这项工程估算未含逐元素、归一化、词嵌入读取、评测、解码或实际 kernel 填充。没有硬件 FLOP 计数器。子进程秒数从拉起到退出，含导入、读数校验、训练、评测、存盘与解码。含准备列给两边各加同一次实测 17.988939 秒（7.485496 秒预处理，10.503443 秒面板准备），不含网络下载、父进程和独立复算。准备时间在重启前采得，加到重启后的记录是折算。

## 3　第二次验证，给两层模型额外的训练步数

[第二次验证前的提交](https://github.com/czp3200-code/LLM/commit/f710b83d677f236cc40ddcbdfba90a86bd2a3403) 固定[规则](cfg/cm-tail.json)和[六本新书](cfg/cm-tail-books.json)。第一次失败已经影响了下一轮训练设计，原六本书和中段只算回归检查。新增《世界大战》《汤姆·索亚历险记》《悲惨世界》《爱玛》《血字的研究》《卡拉马佐夫兄弟》，每本 16,384 个目标。共 196,608 个外部位置加中段 16,384 个，三种子复用。先验排除过往 25 本书的段落和 13 词重叠，存在作者、语言及时代偏差。

**改变的条件**　种子 7361–7363。lean 固定 940 步，1,925,120 个目标，在一次遍历之内。两个对照仍用连续命中规则。所有组均维护从初始参数开始的逐步指数平均，平均权重 ← 0.95×旧平均 + 0.05×本次更新后权重，固定衰减，既不反馈优化器也不参与停止决定。计算量代理在原公式上给三臂每步各加 3N 次逐元素操作。两份权重都评分，部署只需其中一份。raw 对 raw 共用已执行 EMA 更新的训练轨迹，作为输出读法消融，不能当作另跑了一轮。没有同新种子的短程分支，不能拆出延长训练的独立因果贡献。

| 目标值 | 实测后回填 | 验收方法 |
|---|---|---|
| 末两次原始权重及终点 EMA 双窗均 ≤37 | 9/9 | 逐份回查停止点和终点评分 |
| ema_vs_adam，每对计算量比 ≥1.20、强目标 ≥2.00，39 项 PPL 比均 ≤1.02 | 否决，2× 未过，质量失败 1 项，成本失败 0 项 | 最差 1.02542，种子 7363，30155 |
| ema_vs_full，每对计算量比 ≥1.20、强目标 ≥2.00，39 项 PPL 比均 ≤1.02 | 否决，2× 未过，质量失败 2 项，成本失败 0 项 | 最差 1.02256，种子 7361，135 |
| raw_vs_adam，每对计算量比 ≥1.20、强目标 ≥2.00，39 项 PPL 比均 ≤1.02 | 否决，2× 未过，质量失败 1 项，成本失败 0 项 | 最差 1.02753，种子 7363，30155 |
| raw_vs_full，每对计算量比 ≥1.20、强目标 ≥2.00，39 项 PPL 比均 ≤1.02 | 通过，2× 未过，质量失败 0 项，成本失败 0 项 | 最差 1.00377，种子 7361，1998 |

**具体越线位置**　EMA 对 AdamW 在种子 7363 的《相对论》上为 67.1012 / 65.4375，高 2.5425%。直接用末步权重对 AdamW，同一本书高 2.7525%。EMA 对 full 在种子 7361 的《悲惨世界》和《查拉图斯特拉如是说》分别高 2.2563%、2.0137%。超过预登记上限即失败，即使只差 0.0137 个百分点。对 AdamW 的第三个计算量比 1.99351×，不能进位当成达标。通过的 raw_vs_full 是次要比较，不能据此断言两层普遍等价。

主判定为 EMA 对同样采用 EMA 的两种对照，分别记账。下表所有比值都按单个种子列示。任何一个质量门槛越线，整项不计收益。新书、旧书列取六本中最差 PPL 比。

| 输出 / 对照 | 种子 | 对照步 → 候选步 | 含优化器和 EMA 的计算量比 | 新书最大 | 旧书最大 | 中段 |
|---|---:|---:|---:|---:|---:|---:|
| ema_vs_adam | 7361 | 920 → 940 | 2.23663 | 0.96856 | 0.97923 | 0.93323 |
| ema_vs_adam | 7362 | 880 → 940 | 2.13938 | 0.99834 | 1.01948 | 0.94855 |
| ema_vs_adam | 7363 | 820 → 940 | 1.99351 | 0.97168 | 1.02542 | 0.95645 |
| ema_vs_full | 7361 | 660 → 940 | 1.90403 | 1.02256 | 1.02014 | 0.97462 |
| ema_vs_full | 7362 | 620 → 940 | 1.78863 | 0.99346 | 0.99783 | 0.96443 |
| ema_vs_full | 7363 | 580 → 940 | 1.67324 | 0.99242 | 1.00173 | 0.96709 |
| raw_vs_adam | 7361 | 920 → 940 | 2.23663 | 0.97412 | 0.98433 | 0.93789 |
| raw_vs_adam | 7362 | 880 → 940 | 2.13938 | 0.99931 | 1.01600 | 0.93699 |
| raw_vs_adam | 7363 | 820 → 940 | 1.99351 | 0.97043 | 1.02753 | 0.95015 |
| raw_vs_full | 7361 | 660 → 940 | 1.90403 | 1.00098 | 1.00377 | 0.96618 |
| raw_vs_full | 7362 | 620 → 940 | 1.78863 | 0.97264 | 0.97578 | 0.93169 |
| raw_vs_full | 7363 | 580 → 940 | 1.67324 | 0.96198 | 0.97130 | 0.95012 |

[逐项比值](evidence/cm-tail-summary.json) · [18 份绝对评分和摘要](evidence/cm-tail/replay.json) · [原始训练记录](evidence/cm-tail/)

| 训练记录 | 步数 | 原始头 / 尾 PPL | EMA 头 / 尾 PPL | EMA 优于本组原始权重的面板数 | 并发秒数 |
|---|---:|---:|---:|---:|---:|
| [7361-adam](evidence/cm-tail/7361-adam.json) | 920 | 36.62 / 31.01 | 36.48 / 30.95 | 12/13 | 135.049 |
| [7361-full](evidence/cm-tail/7361-full.json) | 660 | 35.62 / 30.58 | 34.67 / 29.64 | 13/13 | 117.424 |
| [7361-lean](evidence/cm-tail/7361-lean.json) | 940 | 34.07 / 29.29 | 33.95 / 29.18 | 13/13 | 83.846 |
| [7362-adam](evidence/cm-tail/7362-adam.json) | 880 | 36.58 / 31.51 | 36.31 / 31.16 | 10/13 | 130.812 |
| [7362-full](evidence/cm-tail/7362-full.json) | 620 | 36.50 / 31.87 | 34.94 / 30.41 | 13/13 | 107.385 |
| [7362-lean](evidence/cm-tail/7362-lean.json) | 940 | 34.67 / 29.81 | 34.57 / 29.83 | 8/13 | 87.860 |
| [7363-adam](evidence/cm-tail/7363-adam.json) | 820 | 36.75 / 31.43 | 36.27 / 31.07 | 13/13 | 122.064 |
| [7363-full](evidence/cm-tail/7363-full.json) | 580 | 35.99 / 31.63 | 35.01 / 30.72 | 13/13 | 103.604 |
| [7363-lean](evidence/cm-tail/7363-lean.json) | 940 | 34.62 / 30.21 | 34.24 / 29.97 | 13/13 | 87.026 |

三个并发进程各用两线程，每轮都有全部方案并轮换种子，每轮结束后同步。九次训练从首个进程启动到最后进程结束共 387.938 秒，不含新增面板准备和后续两次评分。两个新进程分别用 [cm_tail_score.py](cm_tail_score.py) 和 [cm_clean_replay.py](cm_clean_replay.py) 复算，18 份评分摘要一致。模型定义相同。并发会改变资源竞争，禁止以此推出 3090 或独占 CPU 的时间比。T1 最大均值比 0.6974。

### 研发支出与回本

[成本账](evidence/cm-net.json)覆盖本轮 40+12+2+9 次完成的训练，不追溯历史项目、不含 CI、下载、未完成的进程、评测与开发者时间。按前述代理单位，筛选 143.430、第一次比较 61.982、重跑前两份 14.204、追加验证 54.651，合计 **274.267 万亿次估算运算**。不是实际耗电或实测指令数。

假设后续每次同分布、无需再次调参。A、B 取三个种子的对照与候选平均开销，R 为上述全部支出。未来 n 次的净比为 nA/(R+nB)。首次净节省为 floor(R/(A−B))+1，净 2× 需要 A>2B 并满足 n≥2R/(A−2B)。这仅是同规格反复训练时的工程情景，和重复调用推理无关。没有合格比较时不给回本次数。

| 同输出对照 | 通过后的配对中位数 | 三种子最低 | 首次净节省 | 首次净 2× |
|---|---:|---:|---:|---:|
| ema_vs_adam | 不计 | 不计 | 质量或成本未通过 | 不计 |
| ema_vs_full | 不计 | 不计 | 质量或成本未通过 | 不计 |
| raw_vs_adam | 不计 | 不计 | 质量或成本未通过 | 不计 |
| raw_vs_full | 1.7886× | 1.6732× | 94 次 | 按均值不可达 |

## 4　把 1B 和 70B 的开销算清楚

### 4.1　1B 在 RTX 3090 上的配对实验

[配置](cfg/cm-1b-32k.json)与[单卡训练器](cm_pair_train.py)使用随机初始权重。1,002,514,432 参数，18 层、D=2,048、FFN=6,144、16/4 头、词表 32,768、序列 2,048、micro=1、累积 16。两臂用同一份分组倍率 2/1/1.5 和权重衰减，峰值基础 LR=1e−4，80 步预热，固定 1,000 步时域，BF16 autocast、FP32 权重、逐层重计算。此为独立的迁移检查，正式 1B/100B 与 7B/1T 配置仍见[主报告](PRETRAINING.zh-CN.md)。不能把 1,000 步的吞吐当作正式能力。

| 工程核算 | AdamW | 混合 Muon | 解释 |
|---|---:|---:|---|
| 估算参数、梯度和状态合计 | 16.040 GB | 12.567 GB | 868,220,928 个隐藏层元素各少 4 B 二阶矩，差 3.234 GiB。未包含 EMA |
| 单份持久化张量 | 12.030 GB | 8.557 GB | 无梯度，另加索引、头部和 RNG |
| 单步矩阵量 | 198.744 TFLOP | 240.926 TFLOP | 新增 42.182 TFLOP，约 21.22%。不含重计算、逐元素与内存流量 |
| 同质量步数必须减少 | 参照 | 持平 17.51%，2× 为 58.75% | 假设每步同 token 数，解 1/[(1+0.21224265)×步数比] |

这里的 GB=10⁹ B，GiB=2³⁰ B。混合方案只省静态状态，无法保证总峰值下降。一个 6,144×2,048 FP32 矩阵约 48 MiB，短轴 Gram 约 16 MiB，多份临时张量会叠加。只有 [规划结果](evidence/cm-1b-optimizer.json)，尚无 3090 上的峰值、带宽和时间。若后续同时开全参数 EMA，单是这一份 FP32 影子参数就要额外约 4.01 GB，比省下的二阶矩还多。默认 1B 配对不启用 EMA。若试验末段平均，必须重新核算内存及传输。

| 目标值 | 实测后回填 | 验收方法 |
|---|---|---|
| 1B 100 步单卡训练、无 OOM、T1 比值 ≤0.85 | ___ | 两臂各自独立跑，查 events.jsonl、终态峰值与启动哈希，不跨臂恢复 |
| 等质量矩阵量 ≥2× 且同硬件时间缩短 | ___ | 冻结正式多域保留集、比较两臂最早连续达标步，计入额外计算与数据处理 |
| 缩比 CPU 断点 4→8 步一致 | AdamW 85 个、混合 57 个张量对齐，各拒绝 4 类错误 | [CI 8](https://github.com/czp3200-code/LLM/actions/runs/50621716377/job/156200648865)与[记录](evidence/cm-pair-restart.json) |

断点检查用合成输入，独立进程读取按参数名映射的 safetensors 分片，校验 index、提交锚、数据、优化器、版本与随机状态，比较第 5–8 步。错误优化器、错误摘要、错误数据、损坏分片都被拒绝。此实验遇异常中止比较，避免只给一边额外重试。生产自愈仍由主训练器负责。

### 4.2　70B 额外构建的分布式优化器

[结构合同](cfg/cm-70b.json)沿用原先的稠密 40→80 层、条件计算 24→48 层。新增[矩阵归属实现](cm_matrix.py)和[流量核算](cm_matrix_plan.py)。目标是避免每个 TP rank 重复计算相同的极分解。梯度先按原 DP 语义同步，本测试从已同步的动量方向开始。以整块矩阵为任务，按计算量降序分配到负载最小的 rank，打包变长 AllToAll，所属 rank 拼回完整矩阵，只算一次，再将更新按原切分返回。通信组内某 rank 即使没有任务也要参与两次交换。超时或任何单 rank 失败会使整组更新无效，从一致的上个提交恢复，禁止部分参数越步。

| 稠密 80 层、TP8 × PP8 × EP1 × DP8，单个 stage 的一次更新 | 每 rank 发送量 | 每 rank 计算量 | 首要代价 |
|---|---:|---:|---|
| 打包 AllGather，重复计算 | 29.947 GB | 1.653 PFLOP | 每个 rank 做同样的五次迭代 |
| 10 层合并，70 个矩阵分配 | 均值 7.487 GB，最大 7.499 GB | 最大 0.209 PFLOP | 峰值归属矩阵净载荷 4 GiB，尚有拼装、回发和临时内存 |
| 每层分包，逐包取最慢 rank 后相加 | 上界口径 11.325 GB | 上界口径 0.440 PFLOP | 每包最大净载荷 896 MiB，集体通信次数增加 |

这些是[结构推算](evidence/cm-owner-scale.json)，没有加入 DP、PP、训练前后向和实际网络排队。TP 组只统计发送字节，线性模型的均值比 4.00× 不能记入整体提速。令 f 为这段在实测 step 上不可重叠的占比，局部倍率为 r，则上界按 1/(1−f+f/r) 核算。举例，假设 f=0.10、r=4，整步仅约 1.081×。在 70B 条件计算分支 TP1 × PP8 × EP8 × DP8，没有这项 TP 收益。其 48 层共 8,016 个候选矩阵，每次全量更新估算 3.697 PFLOP，避免约 275.817 GB 的逻辑二阶矩总量，均为切分前数字。[逐阶段核算](evidence/cm-spectral-70b.json) 独立于 MoE 派发。70B 按要求排除实机训练。

| 目标值 | 实测后回填 | 验收方法 |
|---|---|---|
| 两个 CPU Gloo rank，完整矩阵归属与单份 FP32 参照逐位相等 | 1、4、7 个矩阵的不同切法及连续 4 次更新通过 | [CI 7](https://github.com/czp3200-code/LLM/actions/runs/50621419875/job/156199719598)与[原始记录](evidence/cm-matrix-gloo.json) |
| 单算子计时，独立于训练验收 | 宽度 64、192、384 时，重复计算耗时/归属计算耗时分别为 1.283×、1.330×、1.864× | 每个实现预热 2 次，交错 10 次，先取双 rank 最大耗时，后取两组中位数之比。合成梯度、Gloo、CPU 单线程每 rank |
| Gram 归约的最大绝对误差 ≤5e−5 且相对误差 ≤1e−4 | 每步归约 5/2/1 次各有 4/32、4/32、12/32 行失败，全部剔除 | [测试代码](cm_matrix_test.py)含零矩阵、随机、低秩和秩一。两 rank 的行存在相关性，最坏相对误差分别约 1.51e−4、1.59e−4、4.19e−4 |
| 70B 等能力整体 10× 挑战 | ___ | 仅结构筛选，需跨规模联合实验证据才改变预算。不能由归属算子、专家稀疏度或前一轮检索分别外推 |

## 5　复现路线

以下命令都在仓库根目录运行。使用全新的输出目录，保留失败日志。Python 3.12，PyTorch 2.8.0，其他依赖见 [requirements.txt](requirements.txt)。若源书版本不符，脚本按哈希停止。原始文本和正式数据不随 Git 分发。

~~~bash
python audit.py
python -m unittest -v cm_cross_tests cm_depth_tests cm_gain_tests cm_tail_tests
python cm_gain.py
python cm_tail_audit.py
python cm_pair_train.py --scale 1b --plan
~~~

CPU 重新训练与独立复算。第一项准备会联网下载缺失的固定语料，第二次新增面板也会下载缺失的六本书。权重只在本机生成。

~~~bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python cm_bare_prepare.py --raw raw --out runs/fresh --download
python cm_bare.py --data runs/fresh/data --panels runs/fresh/panels --out runs/test-a
python cm_clean_replay.py --data runs/fresh/data --panels runs/fresh/panels --folder runs/test-a --proof runs/proof-a.json
python cm_bare_audit.py --folder runs/test-a --prep runs/fresh/cost.json --proof runs/proof-a.json --weights
python cm_tail_data.py --raw raw --data runs/fresh/data --out runs/fresh/extra
python cm_tail.py run --data runs/fresh/data --old runs/fresh/panels --new runs/fresh/extra --out runs/test-b
python cm_tail_audit.py --folder runs/test-b --weights
python cm_pair_check.py
python cm_matrix_test.py
~~~

Windows RTX 3090，Ryzen 7 5700X，64 GiB 级 RAM。预检核对卡型、显存、计算能力、BF16、CPU 和内存容量，DDR4 类型单列。第一轮单卡缩比实验每次训练重新计时并重新准备数据，报告以本机结果为准。ZIP 仅含日志、摘要和硬件信息，无原始语料、模型权重、路径或网络上传动作。哈希校验不能证明硬件身份。

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,SMBIOSMemoryType
& $py cm_machine.py check
if ($LASTEXITCODE -ne 0) { throw "Hardware check failed" }
& $py cm_bare_device.py run --out runs/bare-3090 --download
& $py cm_bare_device.py verify --archive runs/bare-3090/neural-3090.zip
~~~

第一轮退出码 3 表示主比较或强对照未通过，仍有可验日志。第二轮的原始结果来自 CPU。下列脚本将九次训练串行部署至目标 GPU，分开记录训练子进程耗时与峰值，训练后用 CPU FP32 读取保存权重，两次复算比较摘要。验证头尾的早停在 GPU 上用 BF16 autocast。评测所有部署权重及辅助解码的时间没有算入训练子进程，禁止据此宣称端到端时间比。原始权重次要项通过而 EMA 主项失败时，仍返回 3。两份 ZIP 格式不同，不能混用。

~~~powershell
& $py cm_tail_gpu.py run --out runs/tail-3090 --download
& $py cm_tail_gpu.py verify --archive runs/tail-3090/tail-3090.zip
~~~

1B 另用经审核且无泄漏的 reviewed/train.jsonl 与 reviewed/valid.jsonl，输入格式见 [prepare.py](prepare.py)。最低训练 3,276,801 token，验证 8,193 token，分词必须实际产出 32,768 词表。100 步两臂单份 checkpoint 合计约 20.59 GB 另加索引和文件空间。未提供获批的正式语料时，停在规划路径。

~~~powershell
& $py prepare.py --reviewed --raw reviewed --out prod32 --vocab 32768
if ($LASTEXITCODE -ne 0) { throw "Data preparation failed" }
foreach ($arm in @("adam","muon")) {
  & $py cm_pair_train.py --device cuda --scale 1b --data prod32 --arm $arm --out "runs/1b-$arm" --output-on-disk --until 100
  if ($LASTEXITCODE -ne 0) { throw "Pair failed" }
}
~~~

## 6　补充来源、裁决和验收

四类基础来源与第一轮候选（CoLA、WildCat、SMELT、TokenDrop、DeMo、Liger、RoundPipe、FlowMoE、SonicMoE、X-MoE 等）的分级和淘汰理由见[主报告第 2 章](PRETRAINING.zh-CN.md)。本轮额外检索并用公开材料对照本仓实现。下表的论文结果都不折算为本项目成绩。

| ID、分级、可核验锚点 | 核对内容、参数 | 本轮采用范围与未核验项 |
|---|---|---|
| R1 B [Practical Efficiency of Muon for Pretraining](https://arxiv.org/pdf/2505.02222) 公式 1、PDF 第 23 页示例 | 动量与矩阵方向，示例动量 0.95 | 采用隐藏矩阵动量方向，未复现论文集群速度 |
| R2 B [Muon is Scalable for LLM Training](https://arxiv.org/pdf/2502.16982) 第 3 页、表 8 | 五次迭代系数及 0.2 RMS 标定 | 采用该尺度，另记矩阵开销。未照搬论文的规模收益 |
| R3 B [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/pdf/2509.02046) 图 1 | 核查 AdamW 基线调优问题 | 加强对照和同分组实验。本地搜索有限，未证明全局最优 LR |
| R4 B [RWKV](https://arxiv.org/pdf/2305.13048) 第 3.1.1 节，式 11–12 | 前一 token 参与通道混合 | 尝试 1–3 个滞后位置的分通道嵌入，不声称复现 RWKV 递推 |
| R5 B [Primer](https://arxiv.org/pdf/2109.08668) 图 5 | 平方 ReLU | 仅在筛选分支使用，未引入其完整卷积结构 |
| R6 B [Efficient Training of Language Models with Compact and Consistent Next Token Distributions](https://arxiv.org/pdf/2407.02819) 表 1 | 条件分布软标签及 WikiText-103 对照 | 本地用训练集分组统计进行 160–300 步前缀训练，未复现论文压缩器 |
| R7 B [Anytime Pretraining](https://arxiv.org/pdf/2602.03702) PDF 第 9–10 页 Averaging | 原式衰减 2^(−f/t)，半衰期 t/f | 本地采用固定 0.95，半衰期约 13.51 步。这个超参是工程选择，未复制论文的调度 |
| R8 B [DMuon-2](https://arxiv.org/abs/2611.07084) 第 3.2 节，[项目页](https://x-square-robot.github.io/dmuon/) | DP 内完整矩阵归属与 Reduce/Broadcast，直连 arXiv 本次复查不稳定 | 仅借鉴归属设计。本地是 TP 内两次 AllToAll，未验证原系统或多机增益 |
| R9 A（上游未实测）[Dao-AILab/gram-newton-schulz](https://github.com/Dao-AILab/gram-newton-schulz/blob/e45d0aca7083cb275c9a303220c05c4abecd9187/gram_newton_schulz/gram_newton_schulz.py#L33-L74) | 固定提交 e45d0aca7083cb275c9a303220c05c4abecd9187，核对短轴 Gram、重启与 FP16 转换 | 上游仓库执行 `git show e45d0aca7083cb275c9a303220c05c4abecd9187:gram_newton_schulz/gram_newton_schulz.py \| grep 'def _gram_newton_schulz'` 应见 `def _gram_newton_schulz(X: Tensor)`。只核源码，本地 FP32 分段实现失败不能归咎于上游 |
| R10 C [LionMuon](https://arxiv.org/abs/2609.35297) 摘要 | 交替符号和谱方向 | 只作为开发期启发。period=2 为自定义消融，不声称复现，也不进入正式栈 |

### 逐项自审

| 验收范围 | 结论 | 证据或最小修复 |
|---|---|---|
| 40 次筛选、第一轮 12 次训练及中断前两条记录 | ✅ | [筛选账](evidence/cm-screen-work.json)、[重启边界](evidence/cm-bare-boundary.json)、[重启前日志](evidence/cm-bare-prior/) |
| 第一轮 12 份模型脱离训练输入复算 | ✅ | [独立记录](evidence/cm-bare-replay.json)。git 不含权重，重跑第 5 节可在本地逐字节核对当次模型 |
| 第二轮 9 次训练、18 份权重复算 | ✅ | [原始评分](evidence/cm-tail/replay.json)与[复算](cm_tail_audit.py)，等能力门槛单列在第 3 节 |
| 第一轮等质量提升 | ❌ | [六项拒绝](evidence/cm-bare-summary.json)。固定新种子并把部分算力投入多训，复核见第 3 节 |
| 追加验证 raw_vs_full 的 39 项质量上限与基础计算量门槛 | ✅ | [冻结协议](cfg/cm-tail.json)、[逐本比值](evidence/cm-tail-summary.json)和[重算](cm_tail_audit.py)，仅次要对照 |
| EMA 两项主比较、原始权重对 AdamW、所有种子 2× | ❌ | 第 3 节列出实际失败项。冻结下一套独立公开保留集后再验，不放松 2% 门槛 |
| 同分组 AdamW 和混合优化器 CPU 恢复 | ✅ | 仅限 [cm_pair_check.py](cm_pair_check.py) 的 4→8 步 |
| 完整矩阵归属 CPU 双进程数学等价 | ✅ | 仅限 [cm_matrix_test.py](cm_matrix_test.py) 所测形状和更新 |
| 分段 Gram 等价、R9 上游 GPU 复现 | ❌ | 保留整矩阵回退。先复测误差，再单独跑上游 CUDA 实现 |
| 3090 真机、正式 1B/7B、NCCL 多机 | ❌ | 使用第 5 节按机器核对数据、GPU 记录和权重，另做正式集群验收 |
| 70B 等能力成本改善 | ❌ | 按约定只做结构与缩比实验。保留 1.00×，不安排 70B 实机验收 |

上述项目补充[主报告第 12 章](PRETRAINING.zh-CN.md)的 T1–T15，不改变其未通过项。全部账目只针对本项目实验，未做安全能力分级、跨语言迁移和大规模发布审查。只发布源码、配置与去文本指标，原文、权重和正式数据留在本地。任何新语料或外部权重发布均按主报告第 10 章单独审查。
