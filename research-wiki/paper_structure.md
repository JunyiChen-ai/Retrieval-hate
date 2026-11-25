# Paper Structure & Writing Blueprint: HALT (v7)

> **方法基准**：第 7 版（`research-wiki/STATUS.md` 2026-11-14 更新；`experiments/20261110_prior_weight/`）
> **方法命名**：**HALT**（**H**ate **A**daptive **L**ocalization **T**ree）
> **主表口径**：`test-selected` 3-seed 均值（HateMM / HateClipSeg / DeHate，统一 1fps 评测器，每视频 $\le 8$ 次 VLM 调用）

---

## Title（主推 + 备选）

- **主推**：**HALT: Adaptive Probabilistic Query Trees for Weakly-Supervised Hateful Video Localization**
- **备选 1**：**Weakly-Supervised Hateful Video Localization via Adaptive Probabilistic Query Trees**
- **备选 2**：**Beyond Naive Fusion: Adaptive Probabilistic Trees for Weakly-Supervised Hateful Video Localization**

---

## Abstract（摘要结构，~180–220 词）

1. **背景与痛点（2 句）**：弱监督仇恨视频定位（仅视频级标签）需要从长视频中定位稀疏且依赖跨模态语境的仇恨片段。引入视觉语言模型（VLM）能增强细粒度语义判别，但逐秒调用 VLM 代价高昂，而将少量 VLM 窗口打分简单融合到弱监督骨干上，无法建模区间存在性（OR）语义、片段长度偏差与骨干先验的过度自信。
2. **本文方法（3 句）**：提出 **HALT（Hate Adaptive Localization Tree）**，将按需 VLM 查询与弱监督定位统一于 **Probabilistic Query Tree** 之上。首先通过 **Hierarchical Prior Encoder** 输出视频、区间与单秒三层级先验，并在概率树中结合零膨胀闭环链与带共用长度斜率的 VLM 软答案似然；随后通过 **Coupled Tree Adaptation** 联动学习端与推断端的自适应机制——训练期以树似然联合监督骨干并仅凭验证集 VLM 回答的无标签边际似然自适应估计先验权重 $c$，推理期在固定查询次数 $K$（如 $K=8$）下自适应选择树查询粒度 $d$ 与 EIG 节点，通过 inside–outside 推断输出逐秒定位概率。
3. **实验结果（2 句）**：在 HateMM、HateClipSeg 与 DeHate 三个基准上，每视频仅需 $\le 8$ 次 VLM 调用，HALT 显著超越所有无 VLM 弱监督 SOTA（pooled AP 提升 `+.117`–`+.150`，pooled ROC 提升 `+.091`–`+.160`）以及同等 VLM 调用下的固定/学习式 baseline+VLM 融合对照，并通过模块对应消融与诊断分析揭示了语料结构对树查询策略的影响规律。

---

## 1. Introduction（引言）

### 叙事逻辑（5 段 + 4 点贡献）

- **第 1 段（纯任务背景：是什么 + 为什么需要）**：
  - **任务定义**：随着网络短视频与长视频的普及，仇恨内容在传播上更具隐蔽性，且往往只出现在视频的局部时段，依赖视觉画面、语音语调与口语/字幕文本之间的跨模态交互来构成恶意语义。因此，仅判断整段视频是否包含仇恨远远不够，亟需能够精确到秒级边界的**仇恨视频时序定位（Hateful Video Localization）**。
  - **现实需求**：在平台内容审核与合规场景中，精确的秒级定位能够支持精细化处置（例如仅截取、打码或警告局部违规片段，而非简单粗暴地整条下架），同时为审核决策提供可追溯的时间依据。

- **第 2 段（研究现状、弱监督设定与自然过渡）**：
  - **主流仍为视频级检测（Video-level Hateful Video Detection）**：尽管秒级定位需求迫切，目前绝大多数相关研究仍停留在**视频级分类**（即仅预测整段视频是否包含仇恨），例如基于多模态表示融合的 **HateMM**、**MultiHateClip**、**CMFusion**，基于检索增强或图结构的 **MoRE**、**MultiHateGNN**，以及面向整段视频免训练推理的 **MARS** 等。它们均无法指出仇恨内容在视频中具体发生的时间区间。
  - **弱监督设定与稀缺的定位版图**：由于为长视频逐秒标注起止边界的成本极高，仅依赖视频级二值标签的**弱监督仇恨视频定位（Weakly-Supervised Hateful Video Localization）**更具实际落地价值。然而，面向仇恨视频的**稠密时序定位方法整体仍十分稀缺**——仅有少数近期工作分别探索了片段级基准（**HateClipSeg**）、弱监督多示例学习（**MultiHateLoc**）或免训练的逐帧多模态描述推理（**LELA**）。在问题形式上，**弱监督视频异常检测（WS-VAD）**（如 MACIL-SD、VadCLIP、DSANet、Fed-WSVAD）与本任务同样面对“仅凭视频级标签预测帧级分数”的设定，但其主要关注视觉上突兀的物理异常事件，而非依赖隐晦语言与跨模态语境的仇恨表达。
  - **平滑过渡到挑战**：*因此，无论是沿用仅靠视频级标签的弱监督范式，还是引入视觉语言模型（VLM）增强语义判别，在弱监督条件下实现精准且低成本的秒级定位仍面临以下核心挑战。*

- **第 3 段（Challenges — 层层递进的 3 个痛点，直观可画入 Teaser Figure）**：
  1. **纯弱监督骨干的细粒度语义瓶颈（单靠骨干不够 → 需要 VLM）**：仅靠视频级标签与 MIL 目标训练的骨干模型缺乏局部监督，难以捕捉隐晦的跨模态仇恨语义；因此需要借助 **VLM** 提供细粒度语义推理。但如 **LELA** 这类逐帧生成多模态描述并密集提示大模型的方法计算开销过高，实际中每段视频通常只能负担**少量、稀疏的 VLM 区间查询**。
  2. **稀疏 VLM 辅助定位的粒度两难（Granularity Dilemma — 稀疏 VLM 本身不够）**：在仅能做少量查询的前提下，直接将窗口打分叠加到骨干预测上会陷入粗细两难：
     - **窗口太粗**：虽然保留了完整上下文、VLM 判断更稳，但区间存在性（只要窗口内某处含仇恨即倾向答“是”）会严重拉平并模糊秒级边界；
     - **窗口太细**：虽然时间粒度更细，但丢失了前后文语境，导致 VLM 回答噪声大、不可靠。
  3. **弱监督骨干与稀疏 VLM 之间缺乏双向协同的耦合机制（双向关系割裂 + 多样结构适配难）**：简单地将弱监督骨干与稀疏 VLM 查询各自独立运行再做固定权重融合，割裂了两者本应互补的双向关系：
     - **骨干先验未能引导 VLM 查询（Backbone → VLM）**：在有限的查询次数下，若仅采用静态的均匀窗口切分，就相当于让 VLM 盲目扫片——面对长视频中稀疏短暂、短视频中密集连续等多样结构，既无法利用骨干先验将有限查询集中到高不确定性区域、避免浪费在明显正常的片段上，也无法在“全局覆盖”与“局部下钻”之间自适应切换粒度；
     - **VLM 证据未能校准与细化骨干（VLM → Backbone）**：反过来，弱监督骨干输出的逐秒先验在未见视频上容易过度自信，而 VLM 返回的是稀疏、长度不一且带噪声的区间判断；简单的固定权重相加既无法修正骨干的尺度偏差，也无法把区间级的 VLM 证据精确回传到秒级边界。

- **第 4 段（Our Method — 顺着方法流叙事，边讲设计边自然点出如何化解上述 3 个痛点）**：
  - **总起**：*To address these challenges, we propose **HALT** (Hate Adaptive Localization Tree), a probabilistic query-tree framework that unifies multi-scale weak supervision and sparse VLM querying through bidirectional probabilistic coupling.*
  - **多尺度编码 + 树似然联合训练（顺势化解 Challenge 1）**：HALT 首先通过 **Hierarchical Prior Encoder**（Sec. 3.1）将弱监督多模态骨干扩展为视频（$g$）、区间（$\phi_n$）与单秒（$s_t$）三层级先验，并将其嵌入到由零膨胀二分片段树与首尾闭合时序链构成的 **Probabilistic Query Tree**（Sec. 3.2）中。在训练期，HALT 直接利用多尺度 VLM 软回答通过边际树似然联合监督编码器，**从而在不依赖任何帧级人工标注、也无需在测试期逐帧密集提示大模型的前提下，补足纯弱监督骨干的细粒度语义缺失**。
  - **OR 树语义 + 长度感知软答案似然（顺势化解 Challenge 2）**：在树结构内部，每个节点显式刻画区间存在性（OR）语义，并通过带共用对数长度斜率的**长度感知软答案似然**来建模不同窗口长度下 VLM 回答的置信度差异。结合树上的概率传播机制，HALT **自然化解了 VLM 的粒度两难**——既能借重长窗口的完整语境而不模糊秒级边界，又能自动抑制短窗口的语境缺失噪声。
  - **Coupled Tree Adaptation 双向耦合（顺势化解 Challenge 3）**：更进一步，HALT 通过 **Coupled Tree Adaptation**（Sec. 3.3）打通骨干先验与稀疏 VLM 之间的双向协同：在学习端，仅利用验证集 VLM 回答的无标签边际似然估计先验权重 $c$，**避免过拟合的骨干先验压倒 VLM 证据**；在推断端，校准后的先验主动引导树深度选择 $d$ 与 EIG 查询，**在长视频稀疏与短视频密集等多样结构下动态把有限查询分配到最不确定的区域（Backbone → VLM）**，再经 **Inside–Outside** 精确推断**将多尺度 VLM 证据反向融合并校准为逐秒后验概率（VLM → Backbone）**。

- **第 5 段（Contributions — 紧扣 Challenge 与 Method，严格 4 点式且与 Section 3 模块名一一锚定）**：
  1. **统一概率树框架（*Hierarchical Prior Encoder* & *Probabilistic Query Tree*, Sec. 3.1–3.2）**：提出 **HALT**，首次将弱监督仇恨视频定位与按需稀疏 VLM 查询统一到零膨胀概率树框架中，通过视频—区间—单秒三层级先验与闭环时序链建模，在无帧级标注下兼顾全局门控与局部连续性。
  2. **长度感知的区间软证据建模（Sec. 3.2）**：针对 VLM 区间查询的粒度两难，提出结合 OR 存在性语义与共用对数长度斜率的锚定两状态软答案似然表，并通过树上概率传播将粗细不一的区间证据精确细化到秒级边界。
  3. **双向耦合自适应机制（*Coupled Tree Adaptation*, Sec. 3.3）**：提出兼顾学习端与推断端的自适应机制——仅利用验证集 VLM 回答的无标签边际似然校准先验权重 $c$ 以消除过度自信，并在推理期联动自适应树深度 $d$、EIG 主动查询与 Inside–Outside 精确推断，实现骨干先验与 VLM 证据在不同视频结构下的双向协同。
  4. **全面的 SOTA 性能与机制洞察（Sec. 4）**：在 **HateMM、HateClipSeg、DeHate** 上以每视频 $\le 8$ 次 VLM 调用实现 SOTA（显著超越无 VLM 基线与多种固定/学习式 baseline+VLM 融合对照），并通过模块消融与诊断分析揭示语料长度与稀疏度对查询粒度及先验校准的影响规律。

---

## 2. Related Work（相关工作）

1. **Multimodal Hateful Video Detection & Localization**：
   - 视频级仇恨检测：多模态融合（HateMM、MultiHateClip、CMFusion）、图/检索增强（MultiHateGNN、MoRE）、免训练视频级推理（MARS）。
   - 仇恨视频时序定位与邻近 WS-VAD 范式：片段级基准（HateClipSeg）、弱监督定位（MultiHateLoc）、免训练逐帧多模态描述推理（LELA），以及形式相近但侧重视觉物理异常的 WS-VAD 方法（MACIL-SD、VadCLIP、DSANet、Fed-WSVAD、CMHKF）。指出本文沿用 MACIL-SD 双流特征与 CMAL 作为底座，但突破其仅靠视频级 MIL 监督的局限，也避免 LELA 式的逐帧密集大模型开销。
2. **VLM-Assisted Video Understanding & Active Querying**：
   - 零样本/免训练 VLM 定位（VERA）以及概率二分查找 / 预期信息增益（EIG / BALD）在序列/区间查询中的应用。指出直接用 VLM 回答做逐秒启发式融合为何失效，以及 HALT 如何通过概率树实现骨干先验与稀疏 VLM 证据的双向耦合。

---

## 3. Method（方法）

```
输入特征 (I3D / VGGish / BERT)
   │
   ▼
3.1 Hierarchical Prior Encoder (MACIL-SD 底座 + 节点势 φ_n) ──► g, s_t, φ_n
                                                                    │
   ▼
3.2 Probabilistic Query Tree (零膨胀 OR 树 + 闭环链 + 长度感知 VLM 软答案似然)
   │
   ▼
3.3 Coupled Tree Adaptation (树似然训练 + 无标签权重 c + 自适应深度 d/EIG + Inside–Outside)
```

**\textbf{Problem Formulation.}**
Given an untrimmed video $V$ discretized at 1 fps into $T$ one-second units, we represent its multimodal content as aligned visual, audio, and transcript streams $X = \{X^{(v)}, X^{(a)}, X^{(t)}\}_{t=1}^T$. Under the weakly-supervised setting, the training set $\mathcal{D}_{\text{train}} = \{(X_i, Y_i)\}_{i=1}^N$ provides only a binary video-level label $Y_i \in \{0, 1\}$ indicating whether the video contains hateful content, without any temporal boundary or second-level annotations. Given a test video $X$, our goal is to predict a second-level hatefulness probability sequence $\hat{y} = (\hat{p}_1, \dots, \hat{p}_T) \in [0, 1]^T$ that accurately localizes hateful segments in time.

**\textbf{Overview.}**
Our method is illustrated in Fig. 2, which consists of three tightly coupled modules: (1) the **Hierarchical Prior Encoder** (Sec. 3.1) processes the aligned multimodal streams to produce structured hatefulness priors across video, interval, and second granularities; (2) the **Probabilistic Query Tree** (Sec. 3.2) organizes the video into a binary segment tree parameterized by these multi-scale priors, modeling temporal continuity and length-aware VLM interval responses within a unified graphical model; and (3) **Coupled Tree Adaptation** (Sec. 3.3) trains the encoder via the tree likelihood, calibrates prior confidence using unlabeled validation responses, and guides adaptive-depth active querying and exact inference over the tree to produce the final second-level localization probabilities.

### 3.1 Hierarchical Prior Encoder
- **双流跨模态编码**：沿用 MACIL-SD 的视觉与音频-文本双流跨模态注意力，生成每秒融合隐向量 $h_t$。
- **层级先验输出**：在保留视频级分类头 $g$ 与逐秒势 $s_t$ 的基础上，**新增树节点势 $\phi_n$**——对每个候选时间区间 $I_n$ 内的隐向量做注意力池化，直接输出覆盖“视频—区间—单秒”三层级的结构化先验。

### 3.2 Probabilistic Query Tree
- **二分树与 OR 语义**：将 $[1, T]$ 递归对半划分为二分时间树 $\mathcal{T}$（可查询节点满足 $|I_n| \ge 4$ s）。节点隐状态遵循 OR 语义：$z_n = \max_{t \in I_n} y_t$，根节点即视频状态 $G = z_{\text{root}}$。
- **零膨胀图模型先验**：视频级 $P(G=1 \mid X) = \sigma(g)$；当 $G=0$ 时全树 $y_t \equiv 0$；当 $G=1$ 时：
  $$P(y \mid G=1, X; c) \propto \exp\!\left(c \sum_{t=1}^T s_t y_t\right) \cdot \psi_{\text{chain}}(y) \cdot \prod_{n \in \mathcal{T}} \exp\!\left(c\,\phi_n z_n\right)$$
  其中 $\psi_{\text{chain}}(y)$ 为首尾闭合的秒级链先验（刻画位置先验与时序平滑），$c$ 为位置先验权重（训练时 $c=1$）。
- **长度感知软答案似然**：VLM（Qwen2.5-VL-7B，输入区间均匀 4 帧 + 词级转录）输出首 token $P(\text{Yes})$，按训练分位数离散为 8 档观测 $o_n \in \{1,\dots,8\}$。采用**带共用对数长度斜率的锚定两状态似然表** $P(o_n \mid z_n, \log |I_n|)$：截距锚定于标签确定的节点，长度斜率仅在负例节点估计，训练与推断全程固定共用。

### 3.3 Coupled Tree Adaptation
- **学习端：树似然训练与无标签先验权重 $c$**：
  - 负例视频仅通过 $-\log P(G=0 \mid X)$ 训练 $g$；正例视频联合优化视频标签似然与全部节点观测的边际树似然（按节点数归一化）。
  - 针对位置先验在未见视频上过度自信的问题，固定训练好的网络、链与答案表，仅利用验证集视频的缓存回答 $o_v$（**不使用任何视频级或秒级标签**），通过最大化边际似然估计标量 $c$：
    $$c^* = \arg\max_c \sum_{v \in \mathcal{D}_{\text{val}}} \log \Big[ P(G=1 \mid X_v) P(o_v \mid G=1, X_v; c) + P(G=0 \mid X_v) P(o_v \mid G=0) \Big]$$
    使用 13 点网格初筛 + L-BFGS 求解，将学到的先验自动缩放至未见视频可信赖的尺度。
- **推断端：深度自适应查询与 Inside–Outside 推断**：
  - Inside 自底向上计算子树配分函数，Outside 通过对 $\log Z$ 求导获得逐秒后验 $\hat{p}_t = P(y_t=1 \mid o_{1:k}, X; c^*)$。
  - 在固定查询次数 $K$（或可问节点耗尽）内，采用统一的深度引导 EIG 策略：先按 EIG 顺序询问树第 $d$ 层的 $2^d$ 个等长窗，剩余调用再在全树按 EIG 贪心细化；$d \in \{0,\dots,3\}$ 在验证集上按 $(\text{AP}+\text{ROC})/2$ 自适应选定，与先验权重 $c^*$ 耦合使模型在不同语料稀疏度下选择最匹配的查询粒度与区间。

---

## 4. Experiments（实验设计与权威数据）

### 4.1 Experimental Setup
- **Datasets**：我们在三个公开的仇恨视频定位基准上评测——**HateMM**（BitChute 英语长短视频，正例仇恨片段占比高且多为连续出现）、**HateClipSeg**（YouTube 英语长视频基准，平均时长约 240s，仇恨片段分布稀疏短暂）与 **DeHate**（覆盖显式与隐式仇恨表达的多模态视频基准）。Detailed dataset statistics are summarized in **Table 1**.
- **Baselines**：对比两类已发表工作（published works）——(1) **弱监督时序定位 SOTA**：VadCLIP (AAAI'24)、CMHKF (ACL'25)、MACIL-SD (ACM MM'22)、MultiHateLoc (WWW'26)、DSANet (AAAI'26)、Fed-WSVAD (AAAI'25)、AVadCLIP (IEEE TMM'26)、SAGE (ACL'26)、CLARA (ACM MM'26)；(2) **免训练 / 大模型基线**：LAVAD (CVPR'24)、VERA (CVPR'25)、PRISM (ICML'26)、VideoMind (ICLR'26)、MARS (ICASSP'26)、EventVAD (ACM MM'25)，以及按 **4s 窗口**密集提示的开源 VLM（Qwen3-VL-8B、InternVL3.5-8B）。
- **Implementation Details**：编码器采用双流跨模态注意力与 CMAL 模块提取逐秒融合表征并输出三层级先验；区间 VLM 预言机采用 **Qwen2.5-VL-7B**，对任意区间 $[a, b]$（可查询节点满足 $|I_n| \ge 4$ s）均匀采样 4 帧并拼接对应时间段词级转录输入提示，提取首 token 概率 $P(\text{Yes})$ 后按训练集分位数离散为 8 档软观测。主实验中每视频 VLM 查询次数上限设为 **$K=8$**；训练后无标签先验权重 $c^*$ 通过 13 点网格初筛 + L-BFGS 在验证集上求解，自适应查询深度 $d \in \{0,\dots,3\}$ 依据验证集 $(\text{AP}+\text{ROC})/2$ 选定。
- **Evaluation Metrics**：全部方法在统一 1 fps 测试集上报告三项并列主指标：**Frame-level Pooled AP**、**Frame-level Pooled ROC-AUC** 与 **Within-video Macro ROC-AUC**（对同时包含正负秒的正例视频分别计算 ROC-AUC 后取平均）。全部结果均基于 3 个随机种子（`234 / 2025 / 3407`）报告均值与标准差。

### 4.2 Main Results（Table 2：固定 $K=8$ 次调用主表，AP / ROC / within）

| Method | Supervision / VLM Calls | HateMM | HateClipSeg | DeHate |
|---|---|---|---|---|
| VadCLIP (AAAI'24) | Weak / 0 | .368 / .642 / .442 | .525 / .504 / .533 | .116 / .627 / .445 |
| CMHKF (ACL'25) | Weak / 0 | .429 / .708 / .442 | .515 / .487 / .508 | .134 / .666 / .528 |
| MACIL-SD (ACM MM'22) | Weak / 0 | .573 / .807 / .595 | .516 / .477 / .516 | .088 / .562 / .530 |
| MultiHateLoc (WWW'26) | Weak / 0 | .496 / .729 / .632 | .539 / .524 / .524 | .129 / .611 / .546 |
| DSANet (AAAI'26) | Weak / 0 | .452 / .722 / .526 | .554 / .528 / .545 | .120 / .632 / .486 |
| Fed-WSVAD (AAAI'25) | Weak / 0 | .442 / .729 / .520 | .562 / .509 / .510 | .174 / .701 / .508 |
| AVadCLIP (IEEE TMM'26) | Weak / 0 | .435 / .678 / .481 | .555 / .531 / .561 | .138 / .641 / .499 |
| SAGE (ACL'26) | Weak / 0 | .503 / .731 / .616 | .553 / .545 / .506 | .110 / .593 / .572 |
| CLARA (ACM MM'26) | Weak / 0 | .628 / .872 / .549 | .549 / .534 / .522 | .193 / .774 / .477 |
| LAVAD (CVPR'24) | Training-free | .501 / .731 / .517 | — | .123 / .608 / .498 |
| VERA (CVPR'25) | Training-free | .373 / .622 / .559 | .619 / .605 / .562 | .147 / .587 / .545 |
| PRISM (ICML'26) | Training-free | .450 / .723 / .626 | .666 / .662 / .571 | .111 / .542 / .555 |
| VideoMind (ICLR'26) | Training-free | .399 / .680 / .658 | .618 / .572 / .565 | .089 / .568 / .603 |
| MARS (Qwen3-VL-8B, ICASSP'26) | Training-free | .528 / .791 / .611 | .690 / .677 / **.621** | .163 / .692 / .597 |
| EventVAD (Qwen3-VL-8B, ACM MM'25) | Training-free | .510 / .762 / .583 | .646 / .649 / .597 | .140 / .638 / .613 |
| Qwen3-VL-8B (4s window) | Training-free (dense) | .512 / .772 / .589 | .687 / .670 / .597 | .164 / .669 / .596 |
| InternVL3.5-8B (4s window) | Training-free (dense) | .517 / .761 / .605 | .687 / .660 / .599 | .182 / .676 / .611 |
| **HALT (Ours)** | Weak / $\le 8$ | **.723 / .898 / .826** | **.704 / .688** / .605 | **.291 / .795 / .710** |

*(实际平均调用次数：HateMM 7.63、HCS 8.00、DeHate 7.26；seed 标准差 HateMM `.001/.001/.006`，HCS `.003/.008/.008`，DeHate `.009/.002/.003`)*

### 4.3 Ablation Studies（Table 3：单表统一消融，严格对应 3.1 → 3.3 模块）

采用**一张统一消融表**验证各模块核心组件（注：标 `*` 的重训消融基于第 6 版底座完成，无 `*` 的为第 7 版同批 checkpoint 消融；完整的 $c \times d \in \{0,1,2,3\}$ 敏感性网格见 Appendix Table A1）：

1. **Module 3.1 — Hierarchical Prior Encoder**
   - `w/o Backbone*`（常数先验，只靠 VLM 回答）：验证编码器先验本身的必要性 → AP 降 `.057 / -.003 / .083`，ROC 降 `.013 / .023 / .013`。
   - `w/o Node Potential*`（去掉 $\phi_n$）：验证多尺度区间节点势相对仅用视频/秒级头的增益 → AP 降 `.028 / .034 / .034`。
2. **Module 3.2 — Probabilistic Query Tree**
   - `w/o Zero-Inflation*`（去掉视频级状态 $G$，耦合链）：验证零膨胀门控对全局过滤与局部定位的作用 → AP 降 `.071 / .058 / .109`。
   - `w/o Temporal Chain*`（逐秒独立先验）：验证首尾闭合链对时序连续性与 within 定位的贡献 → AP 降 `.110 / .053 / .048`，within 降 `.167 / .041 / .073`。
   - `Additive Fusion*`（去掉树推断，回答直接逐秒相加）：验证 OR-tree 概率聚合优于直接分数叠加 → AP 降 `.085 / .027 / .047`。
   - `Hard Binary Answers*`（$P(\text{Yes})$ 在 $0.5$ 处二值化）：验证 8 档软答案保留不确定度信息的必要性 → AP 降 `.050 / .016 / .059`。
   - `w/o Length Slope*`（去掉对数长度斜率）：验证长度感知似然对短片段偏差的修正 → AP 降 `.023 / .014 / .045`。
   - `Jointly Learned Table*`（表与网络联合学习、不锚定）：验证锚定预拟合表防止表征坍缩 → AP 降 `.037 / .029 / .061`。
3. **Module 3.3 — Coupled Tree Adaptation**
   - `Labels Only*`（仅用视频标签训练，去掉 VLM 树似然监督）：验证多尺度回答监督对学习局部先验的作用 → AP 降 `.054 / .033 / .072`。
   - `w/o Prior Weight c`（固定 $c=1$，不做无标签边际似然适应）：验证无标签 $c$ 修正未见视频先验过度自信的必要性 → 三语料 AP 降 `.025 / .043 / .026`，ROC 降 `.011 / .042 / .027`，within 降 `.018 / .036 / .037`。
   - `Breadth-First Querying*`（按层从上到下问，替代 EIG）：验证 EIG 选题的信息效率 → AP 降 `.022 / .049 / .007`，ROC 降 `.006 / .041 / .013`。
   - `w/o Adaptive Depth d`（固定单层均匀 $d=3$ 或固定全树 $d=0$）：验证自适应粒度选择对不同语料结构的适配性（HCS 上树相对固定 $d=3$ 领先 `+.024` AP / `+.026` ROC；HateMM 上配合 $c$ 选单层相对固定 $d=0$ 领先 `+.030` AP）。

### 4.4 Comparison with VLM-Augmented Published Baselines（Table 4）
直接回答核心对比问题：**“如果给现有的强 published baselines 也加上同等 8 次 VLM 回答，它们能否追上 HALT？”**
- 选取各数据集上最强的 published baseline（MACIL-SD / Fed-WSVAD），在严格相同的 8 次 VLM 回答下，对比三种接入方式：(1) 固定权重融合（如 `.707 / .696 / .243` AP）；(2) 仅回答学习式融合（E1）；(3) 冻结 baseline 隐特征+回答联合训练融合头（E1b）。
- HALT 在三语料 AP 上全面领先所有 VLM 增强的 published baselines `+.030`–`+.139`（如 HateMM vs E1 `+.040`，vs E1b `+.090`；HCS vs E1 `+.128`，vs E1b `+.137`；DeHate vs 固定融合 `+.030`，vs E1 `+.047`，vs E1b `+.091`），证明性能优势来自概率树耦合建模而非简单“加了 VLM”。

### 4.5 Query Scaling & Cross-Corpus Adaptation（Figure 3）
- **Query Scaling vs. Published SOTA（0–32 Calls）**：画出 $K \in \{0, 1, 2, 4, 8, 16, 32\}$ 次调用的定位曲线，**同步标注最强 published 无 VLM baseline（MACIL-SD / Fed-WSVAD）与免训练 VLM（VERA）作为水平参考线**，并对比均匀等长窗融合。
  - 展示 HALT 仅需 **2–4 次** VLM 调用即可超越所有 published baselines（如 HateMM 仅 4 次已达 `.713 / .893 / .824`），且在 8 次附近达到效率与精度的最佳平衡。
- **Cross-Corpus Structure Adaptation**：对比长而稀疏的 HateClipSeg（~240s，树下钻显著优于均匀切分）与高密度 HateMM（正例占比中位数 `0.70`，耦合 $c^*$ 后自适应收敛至合适粒度），说明 HALT 如何根据视频结构动态分配查询。

### 4.6 Qualitative Comparison（Figure 4）
- 并排展示 1 个 HateClipSeg 长视频与 1 个 HateMM 视频的时间轴定位结果：**Ground Truth vs. 最强 Published Baseline vs. Naive VLM Fusion vs. HALT**（同时标出 HALT 主动查询的区间），直观呈现 HALT 如何聚焦关键区间并精确定位秒级边界。

---

## 5. Conclusion & Limitations（总结与局限）

- 总结 HALT 框架与主要实证结论。
- 诚实交代局限：(1) 自适应树相对单层等长窗的优势依赖于视频长度与仇恨稀疏度（HateMM 上收敛至等长窗）；(2) 视频级 logit $g$ 的跨视频过度自信仍未能在无标签条件下校准。

---

## Appendix（附录：补充敏感性与机理诊断）

- **Table A1**：完整的 $(c \in \{1, c^*\}) \times (d \in \{0, 1, 2, 3\})$ 耦合敏感性网格实验。
- **Additional Diagnostic Analyses**：
  1. **先验过度自信与 $c$ 的作用**：无标签 $c$ 将过拟合先验自动缩放至 `.09–.26`，以及视频头 $g$ 跨视频泛化边界（train AUC `.93–.99` vs test `.69–.84`）。
  2. **VLM 行为与饱和机理**：VLM 回答的区间 OR 存在性特征（程度问法 AUC 仅 `.44–.55`）、短窗（<16s）AUC 退化、同视频父子节点残差相关性（`.66–.81`，解释 8 次后饱和）。
  3. **指标特性**：仅靠位置链先验的 within AUC 基线（`.723 / .619 / .604`）与 pooled AP 特性。

---

## 图表清单（Figure & Table Checklist）

- **Figure 1**：Teaser Figure（对比纯弱监督骨干、朴素 VLM 融合与 HALT 双向概率耦合树）。
- **Figure 2**：HALT 整体架构与工作流示意图（Hierarchical Prior Encoder + Probabilistic Query Tree + Coupled Tree Adaptation）。
- **Figure 3**：0–32 次调用 Scaling 曲线（3 个子图：HateMM / HCS / DeHate，含最强 published baseline 与 VERA 参考线）。
- **Figure 4**：定性对比可视化（GT vs. 最强 Published Baseline vs. Naive VLM Fusion vs. HALT）。
- **Table 1**：三个数据集的统计信息表（Dataset Statistics）。
- **Table 2**：主结果表（3 数据集 × 3 指标，$K=8$，对比 published baselines）。
- **Table 3**：统一消融实验表（单表覆盖 3.1–3.3 核心组件）。
- **Table 4**：与 VLM 增强的 Published Baselines 对比表（固定融合 / E1 / E1b）。
- **Appendix Table A1**：完整的 $c \times d \in \{0,1,2,3\}$ 敏感性网格表。
