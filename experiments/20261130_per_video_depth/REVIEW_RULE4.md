# 判定：GO — 规则 4 的四种 STOP 情形都不成立；逐视频规则只能以"替换按语料选 d 的无标签策略规则"的身份加入第 7 版，按 HateMM / HCS 现有数字不能作为 novelty 机制主张，README 须改 10 处（第 6 节）

- 审稿人：独立 agent（Claude Fable），2026-11-30，一次性。只做只读核对（CPU、numpy，HateMM 与 HCS 两个语料）；没有运行训练或 GPU 作业；**没有打开 DeHate 的任何轨迹或结果**（`runs/20261130_per_video_depth/traj/dehate/`、`rule/dehate/` 均未读）。除本文件外没有改动任何文件。
- 代码版本说明：审稿开始时工作区最后一次提交的说明是 "per-video depth: stage A on HateMM and HCS, the rule (first question a leaf below the affordable level -> greedy tree, else sweep), fixed before DeHate is read"（2026-11-30 06:47）；审稿过程中又有一次提交 "per-video first level: vpolicy.py (decision from the greedy first question), train.py first_level per_video, replay of the rule on finished searches, stage A readers"（06:50）。`summarize_rule.py` 未跟踪，`trajlib.py` 有未提交改动（新增 `rule_levels`）。
- 没有以可识别性、可能退化、shortcut 或预期涨幅作为判定依据（规则 4 明文排除）。第 3–5 节里关于数字的内容是对 README 措辞与主张范围的核对，不是 STOP 依据。

## 0. 读了什么

- `experiments/20261130_per_video_depth/README.md` 全文（第 1–4 节）；`dump_trajectories.py`、`eval_rules.py`、`stage_a_explore.py`、`trajlib.py`、`replay_rule.py`、`summarize_rule.py` 开头。
- `RESEARCH_ITERATION_RULES.md` 规则 3、4、7、8、10、11、13、14。
- `experiments/20261110_prior_weight/README.md` 第 9、10 节；`REVIEW_RULE4_R7_FIRST_LEVEL.md` 全文（其中 27 条检索与 5 次全文核对不重复，本次在其基础上补充）。
- 代码：`src/qtl/qtree.py`（`tree`、`depth_nodes`、`F_FRAMES`）、`src/qtl/cpolicy.py`（`run_batch` 的 `first=`）、`src/qtl/policy.py`（`Asker.eig`）、`src/qtl/vpolicy.py`、`src/qtl/train.py` 最后一次提交的改动。
- 结果文件：`runs/20261130_per_video_depth/rules/rules_hatemm.json`、`rules_hateclipseg.json`；轨迹 `runs/20261130_per_video_depth/traj/{hatemm,hateclipseg}/seed*/trial*.npz`（各 60 个）。

代码确认（与 README 第 4 节一致）：

- `qtree.tree`：按 `a + (b - a) // 2` 二分到单秒；`queryable` = 长度 ≥ `F_FRAMES`（4）。长度 l 的节点两个子节点都可提问当且仅当 l ≥ 8。l = 7 的节点有一个 4 秒的子节点仍可提问，所以"叶"的准确含义是"两个子节点不能都提问"，README 括号里的写法是对的。
- `Asker.eig`：第一步的权重只由先验（c·s、c·phi、g）、树和答案表决定，n* 不用任何回答、标签或语料名。
- `vpolicy.first_level`：`leaf = (b - a) < 2 * F_FRAMES`；`leaf and depth > D` 时返回 0（tree 模式），否则返回 D；D = 0 时返回 0。与 README 的规则逐字对应。
- `cpolicy.run_batch(first=)`：每个视频一个节点集合，空集合即贪心；`vpolicy.run` 按视频传入。
- `train.py` 的 `first_level: "per_video"`：选 checkpoint 仍用贪心策略（d = 0）的 validation 判据；停止规则（`adaptive`、`adaptive_voi`）仍读 d = 0 的轨迹；这两点 README 没写（第 6 节第 9 条）。
- README 第 3、4 节的数字是"每个视频取自己那一层的已存轨迹"算出来的；它与按视频传 `first` 实际运行是否逐位相同属于规则 6 code review 的范围，本审稿没有核对。

## 1. 第 1 种情形：检索记录（2026-11-30；WebSearch 29 次，WebFetch 8 次，其中 1 次只读到元数据）

要查的问题：hateful / harmful video 检测或定位里，有没有按视频（按样本）在"非自适应的等长窗全扫"与"自适应的由粗到细 / 按信息增益提问"之间切换，切换依据是模型自己的先验或计划中的第一问；以及任何带逐视频提问安排的 hateful video 工作。任务外：论文需要引用并划清的相关做法。

| # | 查询 | 结果 |
|---|---|---|
| 1 | hateful video detection per-video adaptive query schedule VLM "adaptive" vs "uniform" segments decided per video prior | MARS（2601.15115）、LELA（2602.09637）、InfoShot（2603.17374）、MAESTRO（DSTA 报告）、CLARA（2608.15905）、SCANNER（2602.00132）、2501.15438；无逐视频切换 |
| 2 | hateful video temporal localization 2026 VLM coarse-to-fine questioning number of calls per video adaptive budget arXiv | LELA、MultiHateLoc（2512.10408）、TANDEM（2601.11178）；无由粗到细提问、无逐视频调用数 |
| 3 | harmful video moderation VLM sample-adaptive frame sampling switch between uniform sampling and content-aware selection per video | 2508.10974（稀疏均匀取帧漏掉有害片段）、PoisonVID（2509.20851，针对按提示取帧的攻击）、InfoShot（固定预算的按镜头取帧，TikTok 审核）；无逐视频切换 |
| 4 | "Divide, then Ground" adapting frame selection to query types long-form video understanding uniform sampling global queries | DIG（2512.04000，CVPR 2026）：按问题类型切换，全局问题用均匀取帧，局部问题用按问题选帧；任务外 |
| 5 | CLARA "Clip-Level Multimodal Alignment with VLM-Derived Rationales for Hateful Video Detection" clip sampling method | CLARA（2608.15905，ACM MM 2026）：视频级检测；按话语边界切 clip，消融对比固定 10 秒 clip（HateMM 准确率 .879 对 .837）；切法对所有视频相同，不是逐视频决定 |
| 6 | hateful video detection localization arXiv October November 2026 temporal grounding VLM agent adaptive clip selection HateMM HateClipSeg | MultiHateLoc、TANDEM、HateClipSeg（2508.01712）；未检索到 2026 年 10–11 月的新方法 |
| 7 | video anomaly detection VLM anomaly-focused temporal sampler adaptive sampling density prior scores uniform sampling fallback per video | Holmes-VAU（2412.06171，按异常分数的累积分布取帧）、DUAL-VAD（2509.11605，按异常概率分配帧，同时保持全片覆盖）、SAAF（2610.32486）；用先验分数决定看哪里，但没有逐视频退回均匀取样的规则 |
| 8 | exhaustive search versus hierarchical search beam alignment low SNR exhaustive better adaptive switching between exhaustive and hierarchical | Liu 等（1611.04212）：同样开销下穷举搜索渐近优于分层搜索，低信噪比时差距大；Explore and Eliminate（1812.00508）；hiePM（Chiu–Javidi）；未见按信噪比切换的规则 |
| 9 | Aldridge "Individual testing is optimal for nonadaptive group testing in the linear regime" Ungar threshold adaptive individual testing optimal prevalence | Aldridge（1801.08590，IEEE Trans. IT 2019）：线性区间里非自适应设计下逐个检测最优；Ungar 阈值 p ≥ (3 − √5)/2 ≈ .382 时自适应设计下逐个检测也最优；Bay–Price–Scarlett |
| 10 | noisy 20 questions measurement-dependent noise adaptive versus non-adaptive search gap Kaspi Shayevitz Javidi "Searching with measurement dependent noise" | Kaspi–Shayevitz–Javidi（1408.4073 / 1611.08959，IEEE Trans. IT 2018）：噪声随探测区域大小增长时，自适应与非自适应之间出现乘性差距 |
| 11 | group testing dilution noise larger pools lower sensitivity optimal pool size adaptive hierarchical vs individual testing | 稀释效应：池越大假阴性越多；按稀释效应选池大小（Mathematics 2022；2008.06642；2005.03051）；未见与逐个检测的自适应对比 |
| 12 | "On the fundamental limits of adaptive sensing" Arias-Castro Candes Davenport adaptivity does not help unless signal strong distilled sensing | Arias-Castro–Candès–Davenport（1111.4646）：一般情况下自适应感知不能显著改进；distilled sensing（Haupt–Castro–Nowak）；Castro（1206.0648） |
| 13 | long video question answering adaptive temporal search T* "Re-thinking Temporal Search for Long-Form Video Understanding" VideoAgent VCA tree search self-exploration uniform sampling baseline | T*（2504.02259，CVPR 2025）：先均匀取帧，再在时间和空间上自适应放大；TimeSearch-R（2511.05489）；对所有样本同一流程 |
| 14 | adaptive computation per sample video recognition AdaFrame FrameExit early exiting per-video number of frames dynamic neural networks survey | AdaFrame（1811.12432，CVPR 2019）、FrameExit（2104.13400，CVPR 2021）、Dynamic Neural Networks 综述（2102.04906）：按样本决定看多少帧，需要训练策略或门控 |
| 15 | Bayesian experimental design when is adaptivity beneficial static batch design vs sequential adaptive policy choose per instance "adaptivity gap" information gain hybrid | DAD、Step-DAD（2507.14057）、2303.11582、批量 bandit（2007.01980：臂间差距大时不需要自适应）；未见按实例在静态与自适应设计之间选择的方法 |
| 16 | per-instance algorithm selection survey Kerschke Hoos Neumann Trautmann "Automated algorithm selection" instance features choose algorithm | Kerschke 等（1811.11597，Evolutionary Computation 2019）：按实例特征选算法的综述；选择器一般由带性能标注的数据训练 |
| 17 | informative Dorfman screening heterogeneous risk probabilities high-risk individuals tested individually low-risk pooled McMahan Tebbs Bilder | McMahan–Tebbs–Bilder（Biometrics 2012）：按个体的先验风险概率设阈值，高风险逐个检测，低风险合并检测 |
| 18 | Adaptive-RAG query complexity classifier route between no retrieval single-step multi-step per-query strategy selection | Adaptive-RAG（2403.14403，NAACL 2024）：训练一个分类器，按问题把样本送到不检索 / 单步 / 多步三种策略之一 |
| 19 | BatchBALD greedy top-k acquisition redundant correlated queries joint mutual information batch active learning | BatchBALD（1906.08158，NeurIPS 2019）：逐个取信息增益最大的查询会选到相互冗余的查询；用联合互信息修正 |
| 20 | "Signal-Aware Adaptive Fusion" zero-shot video anomaly detection SAAF efficient VLM calls adaptive per video | SAAF（2610.32486）：帧级变化与漂移两个信号，按阈值在视频级融合，少处理约 30% 的帧；不是提问方式的切换 |
| 21 | hateful OR toxic video detection "uncertainty-guided" OR "information gain" OR "active" segment querying multimodal LLM which segments to inspect | LELA、SafeLens（AAAI-26 demo）、MARS、2508.04900、Ex-ImpliHateVid（2606.11953）；无按不确定性或信息增益选段 |
| 22 | video content moderation LLM per-video adaptive granularity decide coarse whole-video pass or fine segment-level inspection routing unsafe video guardrail 2026 | Filter-And-Refine（2507.17204）、UNIVID、RADAR（ACL 2026 industry）：视频级级联（先粗筛、高风险再送 MLLM）；SafeLens 固定分段；无逐视频决定粒度 |
| 23 | implicit hate video detection ImpliHateVid method 2026 keyframe selection dynamic sampling query-aware frames hateful video LLM | ImpliHateVid（ACL 2025，两阶段对比学习）、Ex-ImpliHateVid（2606.11953，多模态思维链）、KeyVideoLLM；无动态取帧 |
| 24 | zero-shot temporal grounding VLM coarse-to-fine search fallback to dense uniform scan when confidence low per video adaptive strategy selection | FV-Action（2608.08315）、UniTime（2506.18883）、HiTeA、2605.01512（交通事件，两遍流程，第二遍结果按置信度检查决定是否采用）、2609.08850；未见逐视频在两种策略之间选择 |
| 25 | Hwang generalized binary splitting algorithm group testing "n ≤ 2d − 2" test individually otherwise binary splitting | Hwang 的广义二分法（检索结果只确认：每次检测大小为 2^α 的组，α 由剩余项数与缺陷数之比决定）；"n ≤ 2d − 2 时逐个检测"这一条在检索结果里未得到确认，引用前须查原文 |
| 26 | hateful video detection LLM agent "tool" OR "zoom" temporal search iterative clip retrieval "hate" video long-form 2026 arXiv dynamic number of steps per video | LELA、FactGuard（2602.22963，视频假信息，取片段的工具每个样本最多调用一次）、SafeLens、MAESTRO；任务内无命中 |
| 27 | active sensing target search belief-dependent switching between exhaustive scan and bisection posterior matching "sorted posterior matching" OR "hierarchical" noisy search low SNR regime policy | sorted posterior matching（1712.05865）、Chiu–Javidi（2005.07814）、Sznitman 等（ICML 2013）、1612.00583；未见按信念在穷举与二分之间切换的策略 |
| 28 | long video understanding agent decides per question whether uniform sampling suffices or iterative search needed "adaptive" routing frame budget VideoAgent "sufficient" self-reflection confidence stop | Route2Look（Findings of EMNLP 2026：按问题在检索式与生成式取证之间选路）、VideoBrain（2602.04094：学习何时调用 CLIP 检索 agent、何时调用均匀取样 agent）、VideoAgent（2403.10517）、2507.02946、AdaFocus（2605.12954） |
| 29 | Chattopadhyay "Variational Information Pursuit" variable number of queries per sample interpretable predictions sequential query selection mutual information | V-IP（2302.02876，ICLR 2023）：按互信息逐个选查询，后验超过阈值即停，每个样本的查询数不同；2308.12562 |

全文 / 摘要核对（WebFetch）：

- DIG（arXiv 摘要页与 HTML 前 10 万字符）：用一个只读问题文本的 LLM（Qwen3-Next-80B-A3B）把问题分成 global / localized；global 用均匀取帧直接推理，localized 走按问题选帧的流程；不训练；逐问题决定。切换依据是问题文本，不是视频内容或模型的先验。
- CLARA（arXiv 摘要页；PDF 只读到元数据）：把视频建模成 clip 序列，VLM 生成的 rationale 经门控 Transformer 融合；视频级检测。clip 切法与 VLM 调用数在摘要里没有写；检索摘要显示按话语边界切 clip，并与固定 10 秒切法做消融。
- Liu 等（1611.04212，摘要页）：同样训练开销和码本分辨率下，穷举搜索渐近优于分层搜索；波束成形前信噪比较低时穷举搜索的最差频谱效率明显更高。
- Kaspi–Shayevitz–Javidi（1611.08959，摘要页）：噪声随探测区域增大时，自适应与非自适应搜索的定位速率之间有乘性差距。
- Chiu–Javidi（2005.07814，摘要页）：标题 "Low Complexity Sequential Search with Size-Dependent Measurement Noise"；噪声随查询区域增大；提出 dyaPM 与 hiePM 两种自适应策略。
- VideoBrain（2602.04094，摘要页）：VLM 自己判断信息是否够，选择调用 CLIP 语义检索 agent 或均匀密集取样 agent；用带行为约束的奖励和数据分类流程训练"何时调用"。
- 其余条目为检索摘要级。MAESTRO 的全文上一次审稿两次请求都失败，本次没有再取。

结论：

- **任务内（hateful / harmful video 检测、定位）没有逐视频在等长窗全扫与自适应提问之间切换的工作，也没有逐视频的 VLM 提问安排。** 最接近的是：TANDEM 按数据集手动开关时间分段（上一次审稿已核对全文）；CLARA 对所有视频用同一种切 clip 的方式并消融另一种；Filter-And-Refine / RADAR 的视频级级联（决定是否送 MLLM，不决定怎么提问）；MAESTRO 的 global–local 推理循环（只有摘要级信息）。第 1 种情形不成立。
- 任务外需要引用并划清的做法，见第 7 节。按样本在"均匀取样"与"自适应取样"之间切换在长视频问答里已有（DIG、VideoBrain、Route2Look）；本提案与它们的区别是：切换依据是同一个后验模型在任何回答之前算出的第一问（信息增益最大的节点），没有另外的分类器、没有问题文本、不需要训练或标签。这个区别在论文里要写清，不能把"按样本切换"本身写成新东西。

## 2. 四种 STOP 情形

1. **来源方法已用于 hateful video detection / localization**：否（第 1 节）。
2. **纯 training/test ensemble**：否。一个先验网络、一个 VLM、一张答案表、一次树上的精确推断；每个视频只走一条提问轨迹并只出这一条轨迹的分数，两种模式的预测不合并。评估时"从两条已存轨迹里各取一部分视频"是同一策略的等价算法，不是合并预测。
3. **纯 calibration / 后处理 / 平滑**：否。模式在任何 VLM 调用之前决定，它改变的是问哪些节点（读哪些回答）；分数仍由同一次推断直接输出，之后没有作用在分数上的映射。
   - 规则 3 的"按语料路由"：**不是**，把握高。理由：(a) 决定函数的输入里没有语料名，三个语料跑同一段代码、同一个常数；(b) 同一个语料内部视频分到两边：HCS 的 test 视频 54% tree、46% sweep；(c) 它不是视频长度的替身：HateMM 里长度落在 HCS 范围（T ≥ 183 秒，占 HateMM test 的 28%）的视频，tree 模式只有 0–3.5%，HCS 同样长度是 38–67%；(d) 同一语料不同 checkpoint 的 tree 占比差别很大（HCS 60 个 trial：最小 .01，四分位 .41 / .49 / .71，最大 .97），说明它取决于训练出的先验，而不是语料身份。
   - 需要如实写的一点：HateMM 上 96–100% 的视频是 sweep，执行结果与第 7 版在 HateMM 上按语料选 d = D 相同；区别在于这个结果由每个视频自己的先验得出，不由语料或 validation 标注得出。
4. **纯工程技巧**：否，分两层。
   - (a) 规则本身不属于规则 4 列出的四类（只调超参、只换特征、只加数据增强、只改训练配置）：它是提问策略里的一条决定规则，来自 test error analysis（规则 4 明文允许的来源），有可陈述的理由（第一问是粗节点时贪心策略会沿嵌套节点下降，嵌套回答相互重复而答案模型不描述这种重复；第一问是最短节点时贪心策略问的是互不重叠的短节点），并且去掉了一个用 validation 逐秒标注、按语料选的超参数。
   - (b) 规则 4 判的是候选整体：第 6 版 + 位置权重 c + 逐视频规则，仍是完整方法。
   - (c) 放行附带的条件：规则单独拿出来只是一个两分支的判断，按现有数字不能作为 novelty 机制主张（第 5 节）；论文里与 DIG、VideoBrain、informative Dorfman screening 的区别要写清（第 7 节）。

## 3. 对 README 第 3、4 节数字的核对（HateMM、HCS；只读，60 + 60 个轨迹文件）

**与 README 一致的部分**（3 位小数）：第 3 节固定 d 的表全部 7 行 × 2 语料（与 `rules_*.json` 逐格一致）；发现 1 引用的 round / floor / cover 各行；发现 2（P(G) 阈值 .5、.9 的四组数与占比）；发现 3（只在 hateful 视频上用层、反过来）；发现 4 的第一问深度分布（HCS 深度 5 我算得 .33，README .34）与"粗于深度 3 的提问占比"；发现 5 的 k = 3、4、5 三行；发现 6 的 Brier 参照；第 4 节规则表 2 / 4 / 8 / 16 / 32 次的全部 S / O / A 与 tree 占比；敏感性一行（delta ≥ 5）。

**README 没有给、本审稿补算的数**（8 次；S | O | A）：

| 行 | HateMM | HCS |
|---|---|---|
| 全 tree（d = 0） | .693 / .889 / .806 \| .707 / .890 / .760 \| .674 / .881 / .776 | .704 / .688 / .605 \| .704 / .688 / .605 \| .685 / .665 / .600 |
| 全 sweep（d = 3） | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .882 / .804 | .680 / .662 / .610 \| .680 / .666 / .607 \| .668 / .649 / .605 |
| 规则 | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .882 / .800 | .694 / .677 / .621 \| .700 / .684 / .623 \| .683 / .662 / .608 |
| 同一 tree 占比、视频随机分配（每个 trial 5 次抽样的均值） | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .882 / .803 | .692 / .676 / .606 \| .696 / .683 / .607 \| .678 / .657 / .604 |
| 每个 checkpoint 取多数模式 | 同全 sweep | .680 / .662 / .610 \| .697 / .679 / .600 \| .677 / .658 / .604 |
| 反向规则 | .693 / .889 / .806 \| .707 / .889 / .772 \| .674 / .881 / .780 | .686 / .668 / .594 \| .692 / .669 / .618 \| .667 / .649 / .598 |

- 规则 S 读法的 seed 标准差：HateMM .001 / .001 / .006，HCS .008 / .016 / .013（第 7 版 HCS .003 / .008 / .008）。
- 每个 trial 的 tree 占比（8 次）：HateMM 中位数 .00、最大 .10，三个 S trial 都是 .00；HCS 最小 .01、四分位 .41 / .49 / .71、最大 .97，三个 S trial 为 .43 / .48 / .43。HCS 上 trial 的 tree 占比与该 trial "全 tree 减全 sweep"的 (AP + ROC) / 2 之差相关 .42，与 c 相关 −.18。
- HCS test 是 79 个视频，其中 69 个 hateful；tree 模式约 43 个视频。hateful 视频 58% 在 tree 模式，非 hateful 视频 27%。
- "第一问短于 l 秒"换不同阈值（其余不变）：

  | 阈值 l | HateMM S \| A（tree 占比） | HCS S \| O \| A（tree 占比） |
  |---|---|---|
  | 6 | .723 / .898 / .826 \| .692 / .882 / .803（.01） | .687 / .671 / .620 \| .697 / .678 / .612 \| .679 / .661 / .610（.33） |
  | 7 | .723 / .898 / .826 \| .693 / .882 / .802（.01） | .687 / .671 / .619 \| .692 / .685 / .610 \| .681 / .661 / .608（.46） |
  | 8（规则） | .723 / .898 / .826 \| .692 / .882 / .800（.02） | .694 / .677 / .621 \| .700 / .684 / .623 \| .683 / .662 / .608（.54） |
  | 9 | .722 / .898 / .826 \| .691 / .882 / .798（.03） | .699 / .679 / .625 \| .698 / .690 / .617 \| .684 / .662 / .610（.59） |
  | 12 | .723 / .898 / .826 \| .693 / .883 / .797（.04） | .702 / .683 / .620 \| .699 / .690 / .616 \| .685 / .664 / .609（.65） |
  | 16 | .715 / .897 / .820 \| .686 / .881 / .791（.07） | .700 / .680 / .610 \| .705 / .682 / .613 \| .684 / .664 / .604（.74） |

  HCS 的第一问长度分布在阈值附近很密（4 / 5 / 6 / 7 / 8 / 9 秒各占 18 / 15 / 13 / 8 / 4 / 4%），阈值每动 1 秒 tree 占比变 5–8 个点；S 读法 AP 在 7 / 8 / 9 / 12 秒是 .687 / .694 / .699 / .702，A 读法 .681–.685。HateMM 在阈值 ≤ 12 秒时不变，≥ 16 秒时 S 读法 AP 降 .006–.008。两个语料上都可用的阈值区间约为 8–12 秒，8 在这个区间的下沿。
- 叶条件与视频长度：HCS 上 T 在 [183, 224) / [224, 256) / [256, 300) 的视频，tree 模式占 58 / 67 / 43%，而 delta ≥ 5 的占 58 / 75 / 63%。T ≥ 256 秒时深度 5 的节点不短于 8 秒，要到深度 6 才算叶。

## 4. 规则 13

- **规则里有没有按语料的东西：没有。** 一条规则、一个常数（`F_FRAMES` = 4，对应 8 秒）、D = floor(log2 B) 由预算给出；不读 validation 或 test 标注，不读语料名；三个语料同一段代码（`vpolicy.py`、`train.py` 里没有语料分支）。各语料 tree 占比不同（HateMM 2%、HCS 54%）是规则的输出，性质与各视频分数不同一样，不是按语料的设置。
- 与第 7 版按语料选 d 相比，上一次审稿留给用户裁定的两点（"d = 0 与 d = log2 B 等于按语料开关 EIG 选节点"、"用 validation 逐秒标注做 trial 内第二次选择"）在本提案里不再出现。按条文，规则 13 与 14(c)、14(e) 的"无按语料分支选择"满足；按目的也比 validated d 更站得住。把握约 85%。剩下的不确定来自：执行结果上 HateMM 几乎全是 sweep、HCS 一半一半，读者看到的仍是两个语料实际执行的提问方式不同；这需要在论文里如实写成"同一规则的输出"，并报各语料、各预算的 tree 占比。是否需要用户裁定：不需要为规则 13 单独裁定；但第 5 节的主张范围要交给用户。
- **"叶"是不是隐藏的手设常数：是一个绝对时长阈值（8 秒），但不是按语料设的，也不是为本规则新设的。** `F_FRAMES` 是每次提问的帧数，早于本提案、三语料相同，所以规则 13 没有问题。对用户的规格（README 第 1 节："常数三语料相同，且不由 test 或 validation 标注定出；若需要从 test 结果读出的常数，结果写成 developmental"）：数值没有从标注读出；但规则的形式（叶条件，而不是 delta ≥ k、P(G) 阈值或长度规则）是读了 HateMM / HCS 的 test 结果后在约 40 个变体里选出的，并且 8 秒恰好落在两个语料可用区间（约 8–12 秒）的下沿这件事只是这两个语料上的观察，不是推导。阈值随每次提问的帧数变化；在现有回答上只把阈值换成 16 秒（其余不变），HateMM 的 S 读法 AP 降 .008。所以：HateMM / HCS 上的数字是 developmental（规则 10），规则对一个与它无关的设计常数有依赖，这两点要写进 README 和论文的局限里（第 6 节第 2、3 条）。

## 5. 能主张什么，规则 14(g) 需要什么消融

**可以写的**："第 7 版里按语料、用 validation 逐秒标注选的首层深度 d，换成每个视频由自己第一问决定的规则；不用标签、不用语料身份、不新增数值常数；HateMM 上与第 7 版相同，HCS 上 AP / ROC 低 .001–.011（视读法）、within 高 .007–.018。"这是关于统一性和去掉标注依赖的陈述。

**按现有两个语料的数字不能写的**：

1. "逐视频决定比按语料决定好"。HateMM 上规则就是全 sweep；HCS 上规则在 AP / ROC 上不高于第 7 版（S −.010 / −.011，O −.004 / −.004，A 配对 −.001 / −.003），高的只有 within。
2. "规则是带来涨点的 novelty 机制"。14(g) 要求去掉后三 seed 均值降 ≥ .01（AP 或 ROC）且全部主数据集都满足。去掉规则有两种自然做法，8 次时规则减去它们：

   | 去法 | HateMM（S \| O \| A 配对） | HCS（S \| O \| A 配对） |
   |---|---|---|
   | 全 tree | +.030 / +.009 \| +.016 / +.008 \| +.018 / +.001 | −.010 / −.011 \| −.004 / −.004 \| −.001 / −.003 |
   | 全 sweep | .000 / .000 \| .000 / .000 \| .000 / .000 | +.014 / +.015 \| +.020 / +.018 \| +.015 / +.013 |

   每一种去法都只在一个语料上降 ≥ .01。HateMM 对"全 sweep"、HCS 对"全 tree"已经不满足，DeHate 的结果改变不了这一点。所以按 14(g) 的条文，规则不能列为 novelty 机制。
3. "逐视频的分配本身有效"。HCS 上规则比"同一占比、随机分配"高 A +.005 / +.005 / +.004、S +.002 / +.001 / +.015、O +.004 / +.001 / +.016；比"每个 checkpoint 取多数模式"高 A +.006 / +.004 / +.004。AP / ROC 上都在规则 8 的 .005 噪声带附近，没有到 .01；方向是对的（反向规则 A −.016 / −.013 / −.010），within 上有 +.015 左右（S、O）。HateMM 上无法检验（tree 模式 2%）。

如果要把"对任何一个三语料统一的固定策略，规则都至少在一个语料上高 ≥ .01，且在任何语料上都不低 .005 以上"当作 14(g) 的读法，这是改规则的读法，需要用户裁定（规则 11）；并且 HCS 的 S 读法（−.010）目前也不满足后半句。

**若要按 14(g) 检验，需要的消融行**（三语料、3 seed；最终应在按规则 7 用 `first_level: "per_video"` 重新搜索出的 test 选 trial 上做，同一 checkpoint 只换策略）：
(1) 全 tree；(2) 全 sweep（d = D）；(3) 第 7 版 validated d（参照行，不是消融）；(4) 同一 tree 占比、视频随机分配（多次抽样取均值）；(5) 每个 checkpoint 取多数模式（同一无标签信号的 checkpoint 级开关，用来区分"逐视频"与"逐模型"）；(6) 反向规则；(7) 阈值敏感性（第一问短于 6 / 8 / 12 / 16 秒，delta ≥ 4 / 5 / 6）；(8) 位置权重 c 的 14(g) 消融在新规则的配置上重做：c = 1 时第一问会变、模式随之变，"模式重新决定"和"模式保持不变"两种都报。

**沿用自第 7 版、需要一并交给用户的事**（不是 STOP 依据）：在规则下，预算为 2^D 时没有任何视频走由粗到细的嵌套提问——sweep 模式里 EIG 只决定顺序；tree 模式的视频（HCS 上第一问深度为 5 或 6）贪心策略 97–99% 的提问落在深度 ≥ 3 的节点上。HateMM 98% 的视频是 sweep，"由 EIG 选节点"在 HateMM 上仍然得不到 14(g) 的下降（上一次审稿第 2 节 (c) 最后一条已记录，本提案没有改变它）。树作为推断结构（不同长度节点上的精确后验）不受影响。

## 6. README 必须改的点

1. **第 4 节按第 1 节预先写好的 A1、A2 逐条写出 HCS 的结论，不只给差值。** 8 次：S 读法对第 7 版 −.010 / −.011（规则的 seed 标准差 .008 / .016），A2 在 S 未满足；较好的固定行是 d = 0（.704），A1 第二款（AP 不低于较好固定行 .005 以上）在 S 未满足；O（−.004 / −.004）与 A（配对 −.001 / −.003）满足。2 次：S −.005 / −.009，ROC 超出容差。32 次：A −.010 / −.007，S 的 AP −.008，O 的 ROC −.006，未满足。"S 的 trial 是按贪心策略的目标值选出的"这句解释可以保留，但要补上对称的事实：HateMM 的三个 S trial 是按 d = 3 的目标值选出的，规则在这三个 trial 上 tree 占比为 0，所以 HateMM 上 S 相等同样带选择偏向。
2. **"No constant is new … nothing is fitted" 改写。** 写成：没有新增数值常数；叶条件等于"第一问短于 8 秒（2 × F_FRAMES）"这一绝对时长阈值；规则的形式是读了 HateMM / HCS 的 test 结果后，在长度规则 27 个、P(G) 阈值 5 个、深度阈值 6 个和两个变体里选出的，HateMM / HCS 上的数字是 developmental（规则 10）；并给出阈值敏感性表（第 3 节）与"规则依赖每次提问的帧数"这一局限。
3. **"The leaf condition is the parameter-free form of delta >= 5" 改成准确描述。** l* < 8 秒只在 128 ≤ T < 256 时等于 delta ≥ 5；T ≥ 256 时等于 delta ≥ 6，64 ≤ T < 128 时等于 delta ≥ 4，T < 64 时恒为 sweep。HCS 上 T 在 [224, 256) 的视频 tree 模式 67%，[256, 300) 的 43%（delta ≥ 5 的占比是 75%、63%）：叶条件带有对视频长度的依赖，要写出来。
4. **第 3 节"What this says about the cause"最后一句的两个括号改掉。** "(where it is at least as good as the level on both corpora)"：HateMM 上这组视频只占 2%，规则与全 sweep 的配对差是 .000 / .000 / −.004，无法检验；证据只在 HCS。"(where the level is better on both)"：HCS 上 delta ≤ 4 的视频，层在 AP / ROC 上不更好（k = 4 行对 d = 0：A −.001 / −.001，S −.003 / −.006），只在 within 上高（A +.009，S +.015）。
5. **第 3 节发现 1 的两句分组用了不同读法**（第一组按 A 判 HCS，第二组按 S 判 HCS）。round12 按 A 读，HCS 是 .680 / .664（对贪心 −.005 / −.001，在 .005 内），HateMM 的 S 只低 .003——按第一句的写法它是反例。统一用一种读法重写，并写明：按 A 读法 round12 在两个语料的 AP 都在 .005 以内（HateMM .692 / .877，ROC 低 .005；HCS .680 / .664），"长度不能区分两种情况"只在 S / O 读法和 within 上成立。另外 floor4、floor6 也属于第一组（HateMM S .693、.690，降 .030、.033），".023–.029"的范围要改。
6. **第 1 节把 O 读法称为 "the rule-7 value of a policy on these checkpoints"，改称"同一批 checkpoint 上的重放读数"。** 这些 checkpoint 的 trial 10–19 的超参数是 TPE 按第 7 版的目标值提出的，O 不是新规则按规则 7 / 14(a) 的搜索结果。写明：若采用本规则，须用 `first_level: "per_video"` 按规则 7 重新搜索后才能按 14(a) 报数，或由用户裁定接受重放。
7. **第 4 节写明"逐视频"这一点的证据范围**，并把三行对照加进表：同一占比随机分配、每个 checkpoint 取多数模式、反向规则（数字见第 3 节）。要写的事实：HateMM 上 96–100% 的视频是 sweep，逐视频决定在 HateMM 上没有被检验；HCS（test 79 个视频）上逐视频分配相对随机分配的 AP / ROC 差在 .005 左右；HCS 各 checkpoint 的 tree 占比从 .01 到 .97。
8. **"Held-out check: DeHate" 一段补三点**（在读 DeHate 之前）：(a) DeHate 的 checkpoint 也是第 7 版按 test 目标选出的，"held-out"只指规则的形式没有看过 DeHate，S 读法同样偏向第 7 版；(b) `20261110_prior_weight` 第 10 节已记录 DeHate 上各 d 的差别在 .007 以内，所以 A1 / A2 在 DeHate 上通过只说明"规则没有造成损失"，不说明逐视频决定有效——这个读法要预先写明，并预先登记第 7 条的三行对照在 DeHate 上的读法；(c) 写明 DeHate 不通过时怎么处理，以及读过 DeHate 之后不换成敏感性变体（delta ≥ 5、阈值 12 秒等），否则 DeHate 不再是 held-out。
9. **补一段 "What is and is not claimed"**（现在没有），内容按第 5 节；并写明三件代码里已经如此、README 没写的事：选 checkpoint 仍用贪心策略（d = 0）的 validation 判据，搜索开始后不改成按规则的轨迹选；停止规则仍读 d = 0 的轨迹，与固定预算下的规则是两个不同的提问策略，论文报哪一个要写清；D = floor(log2 B) 依赖预算，不同预算的轨迹不嵌套，预算曲线每个点标出 tree 占比。
10. **小处。** (a) 第 4 节 "the complete level of 32 windows is better for every HCS video"：数字只说明"全部视频用完整层"比规则的混合好（A .726 / .698 对 .716 / .691），不是逐视频的结论。(b) 发现 4 "delta ≥ 4 的视频 84–95% hateful"：HateMM delta = 5 这组是 75%（占 2%）。(c) 发现 1 "64–128 秒与 180–256 秒两个区间层都领先"：同一输出里 128–180 秒区间层落后 −.012 / −.016，0–32 秒 −.009 / −.001，应一并写出。(d) 第 4 节 HCS 8 次 A 的差写 −.002 / −.003 / +.008 是取整后相减，配对均值是 −.001 / −.003 / +.007；32 次 within 是 −.006。(e) 第 4 节的表写明来源文件；`summarize_rule.py` 与 `trajlib.py` 的改动在读 DeHate 之前提交。

## 7. 论文须引用并划清的文献

- **按样本在均匀与自适应取样之间切换（长视频问答）**：DIG（arXiv 2512.04000，CVPR 2026；LLM 读问题文本分类）、VideoBrain（2602.04094；训练出的调用决定）、Route2Look（Findings of EMNLP 2026）、Adaptive-RAG（2403.14403，训练的分类器按问题选策略）。区别：本方法的切换依据是同一后验模型在任何回答之前的第一问，不训练、不用标签、不看问题文本。
- **先验决定粗查还是细查（分组检测）**：informative Dorfman screening（McMahan–Tebbs–Bilder，Biometrics 2012：按个体先验风险设阈值，高风险逐个检测、低风险合并）；Ungar 阈值与 Aldridge（1801.08590）；上一次审稿的 Bay–Price–Scarlett、两阶段设计。Hwang 广义二分法的"逐个检测"条件引用前须查原文。
- **回答可靠性随查询大小变化时自适应与非自适应的优劣**：Kaspi–Shayevitz–Javidi（1611.08959）、Chiu–Javidi（2005.07814）、稀释效应下的池大小选择；Liu 等（1611.04212：低信噪比时穷举搜索优于分层搜索）；Arias-Castro–Candès–Davenport（1111.4646）；上一次审稿的 Jedynak–Frazier–Sznitman 2012、FV-Action（2608.08315）。
- **逐个取最大信息增益会选到相互重复的查询**：BatchBALD（1906.08158）——对应 README 给出的"嵌套节点回答重复"这一理由。
- **按样本的计算量**：AdaFrame、FrameExit、Dynamic Neural Networks 综述；V-IP（2302.02876）；按实例选算法的综述（Kerschke 等，1811.11597：选择器通常由带性能标注的数据训练，本规则不是）。
- **视频异常检测里用先验分数决定看哪里**：Holmes-VAU（2412.06171）、DUAL-VAD（2509.11605）。
- **任务内**：TANDEM（2601.11178，按数据集手动开关时间分段）、CLARA（2608.15905，统一的按话语切 clip，消融固定长度）、Filter-And-Refine / RADAR（视频级级联）、LELA、SafeLens、MAESTRO。

## 8. 非阻断备注

1. 实现（`vpolicy.py`、`train.py` 的 `per_video`、`replay_rule.py`）在本审稿完成前已提交；规则 4 放行，不需要回退，但规则 6 的 code review 仍要做，其中要核对"取已存轨迹"与"按视频传 `first` 实际运行"的数字相同。
2. HCS 的 test 只有 79 个视频（10 个非 hateful），规则 S 读法的 seed 标准差 .008 / .016；HCS 上 .005–.010 量级的差不足以区分规则的各个变体，汇报时不要把阈值 8 / 9 / 12 秒之间的差别当作结论。
3. 规则在 HCS 上相对全 tree 的净效果是用 AP（S 读法 −.004 到 −.010，2–16 次；A 读法在 ±.003 内）换 within（S 读法 8 次 +.016，16 次 +.017）；32 次时 tree 模式的 30% 视频用贪心策略反而比完整的 32 窗层差。README 给出的"第一问是叶的视频更适合贪心策略"这一理由在 32 次时不成立，写理由时要限定预算范围。
4. A1 用三语料 AP 的算术平均，三个语料的 AP 量级不同（约 .72、.70、.29），平均值主要由 HateMM、HCS 决定；汇报时把三个语料分开列。
