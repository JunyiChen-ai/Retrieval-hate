# 判定：PASS — 审查中发现 1 个 bug（`summarize_rule.py` 的逐 seed 输出把 seed 234 与 seed 2025 的 trial 对错），已于 2026-11-30 07:15 在工作区修复，修复已确认；`vpolicy.py`、`train.py` 的 `per_video`、`replay_rule.py`、`dump_trajectories.py`、`trajlib.py`、`eval_rules.py`、`stage_a_explore.py` 没有发现会改变数字的 bug

- 审稿人：独立 agent（Claude Fable），2026-11-30，规则 6，一次性。
- 代码版本说明：最后一次提交 "per-video first level: vpolicy.py (decision from the greedy first question), train.py first_level per_video, replay of the rule on finished searches, stage A readers"（2026-11-30 06:50）及其前两次触及 `experiments/20261130_per_video_depth/` 的提交；工作区另有未提交改动 `trajlib.py`（`rule_levels`、`first_question`、`sweep_cap`、`readings` 返回 `seeds`）、`eval_rules.py`（`rule*` 行）和未跟踪的 `summarize_rule.py`，一并按工作区现状（07:15 的版本）审。这些未提交文件含 B1 的修复，在别的机器上用之前需要先提交。
- 做了什么：读代码；CPU 上用合成输入检查纯函数与选择逻辑；只读核对 `runs/20261130_per_video_depth/` 下已有的结果文件。没有运行训练、缩短训练或 smoke。没有计算任何哈希。除本文件外没有改动任何文件（检查脚本在会话 scratchpad，运行时不写 `__pycache__`）。
- DeHate：只读了 `traj/dehate/` 来核对"回放的固定深度轨迹 vs 搜索存的数字"和"首问在 GPU 搜索与 CPU 回放之间是否一致"（第 7 问与备注 2、3）；没有在 DeHate 上计算逐视频规则的任何数字。确认 B1 修复时用 grep 看到了 `summary.out` 里 DeHate 的逐 seed 行，没有用于本审查的任何判断。

## 审查中发现、已确认修复的 bug

**B1. `experiments/20261130_per_video_depth/summarize_rule.py:67`、`:69`（打印在 `:82-84`）：逐 seed 数字取错 trial（07:00 的版本）。**
- 原因：`trajlib.readings` 的 `S_trials` / `O_trials` 按 `sorted(seeds)` 排列（`trajlib.py:111`、`:112`、`:116`），字符串排序结果是 `seed2025, seed234, seed3407`；07:00 版本的 `summarize_rule.py` 用 `enumerate(tl.SEEDS)`（`trajlib.py:17`，顺序 `seed234, seed2025, seed3407`）去配对，于是 seed 234 取到的是 seed 2025 选中的 trial 号，seed 2025 取到的是 seed 234 选中的 trial 号。两个 trial 号都存在，所以不报错。
- 当时受影响的数字：`summary_<corpus>.json` 里每个预算、每一行的 `S_per_seed` / `O_per_seed`，以及 8 次调用时打印的 "per seed (234 / 2025 / 3407)" 行。07:12-07:13 写出的文件（8 次调用）：HateMM 四行（fixed0 / fixedD / validated / rule）的 S 与 O 在 seed 234、seed 2025 全错，例如 validated 行 S 写 seed 234 = .693 / .883 / .807（实际是 seed 234 的 trial 16），正确值是 trial 11 = .724 / .897 / .834；HCS 的 S 恰好不错（两个 seed 都选 trial 18），O 的 fixedD 行与 rule 行错（rule 行 O 写 .693 / .661 / .634 与 .672 / .626 / .603，正确值 trial 15 = .690 / .688 / .609 与 trial 10 = .706 / .671 / .635）。
- 当时不受影响：`S`、`O`、`A` 均值，`S_std`、`O_std`，"rule minus …" 差值，`replay_check`，树模式统计；README 第 3、4 节没有引用逐 seed 数字。
- 修复（07:15，工作区，未提交）：`readings` 返回 `"seeds"`（`trajlib.py:114`），`summarize_rule.py:67`、`:69` 改为 `enumerate(R["seeds"])`，打印行按 seed 名取字典值（`:82-84`）。
- 修复确认：07:15-07:18 重新生成的 `summary_hatemm.json`、`summary_hateclipseg.json` 在 8 次调用、四行 × S / O × 三个 seed 共 48 个逐 seed 值上，全部等于按 (seed, 该 seed 选中的 trial) 从 `trajlib` 直接算出的值；`summary.out` 的 HateMM validated 行 S 现为 .724 / .897 / .834; .722 / .896 / .824; .722 / .899 / .821。07:15 之前从旧文件或旧输出抄下的逐 seed 数字作废。

## 七个问题

### 1. `first_level` 为 0 或 `"validated"` 时 `train.evaluate()` 是否不变 — 不变
- 三次提交对 `src/qtl/train.py` 的全部改动：import（`:72`）、注释（`:97-99`）、断言放宽（`:307-308`）、`per_video` 的 summary 行（`:507-510`）、`evaluate()` 内 `:573-576`、`:599-608`、`:612`、`:614-621`、`:632-633`、`:638`。
- `per_video` 为假时：`:576` 的 `if validated or per_video` 等于原来的 `if validated`；`:599` `rt, val_dB = traj[dB][1], vals[dB]` 加 `:612` `"val": val_dB` 等于原来的 `rt = traj[dB][1]`、`"val": vals[dB]`；`:600-608`、`:614-621` 整块跳过；`:622-629` 的 `validated` 分支未改；`:630-633` 的日志串在 `validated` 时仍是 `" | first level %d" % dB`，在 0 时仍是空串（条件表达式右结合）；`:638` 在 `validated` 时仍写 `adaptive_first_level = 0`，在 0 时不写。
- `:308-311` 的断言对 0 不触发（与原来一致），对 `"validated"` 条件相同。写出的文件名（`scores_test_fixed<B>.jsonl`、`fixed<B>_depth<d>`）未变。

### 2. `vpolicy.first_level` 是否等于 README 第 4 节；收到的节点号是否是同一 T 的 `qtree.tree(T)` 节点号 — 是
- `src/qtl/vpolicy.py:29` D = floor(log2 budget)（budget < 1 时 0）；`:30` 无可问节点或 D = 0 返回 0（budget 0、1 即贪心）；`:34` 叶 = 长度 < 2 × `qtree.F_FRAMES`（`qtree.py:25`，= 8 秒）；`:35` 叶且深度 > D 返回 0，否则返回 D。与 README 第 4 节逐条一致。
- CPU 穷举：T = 1..699 的全部可问节点 × 预算 0 / 1 / 2 / 3 / 4 / 5 / 6 / 8 / 12 / 16 / 32，共 1,121,065 个 (T, 节点, 预算)，与按 README 文字独立写出的判定 0 处不符；"长度 < 8 秒" 与 "两个子节点不能都被问"（`qtree.py:56` queryable = 长度 ≥ 4）在全部节点上等价；`np.floor(np.log2(B))` 对测试的全部预算等于整数位长减一。
- 节点号来源：`cpolicy.run_batch` 里 `Ts = [store.T[v] ...]`（`cpolicy.py:275`），`_vt(T)` 用 `qtree.tree(T)` 的 `queryable` 下标作 `q_ids`（`:20-23`，`src/qtl/policy.py:48`），选中的 `node = asker.q[cand][j]`（`:394`、`:439`），记录进 `out[b]["asked"]`（`:514`）。`train.evaluate` 用 `ev.store.T[v]` 与 `r["asked"][0]`（`train.py:605`），`ev.store` 就是传给 `run_batch` 的同一个 store（`train.py:145`、`:178`）；`vpolicy.first_questions` 取 `runs[v]["asked"][0]`（`vpolicy.py:50`），`vpolicy.run` 用同一个 `store.T[v]`（`:59`）。
- 没有可问节点的视频（T ≤ 3）：`asked` 为空 → `None` → 0（`train.py:605`、`vpolicy.py:50`、`:30`）。合成检查中 T = 3 的视频走到这一支。

### 3. 两条代码路径的贪心首问是否同一节点；答案或标签是否影响它 — 同一节点；不影响
- 两条路径在第 0 步做同一件事：同一批（按 T 排序后按 `eval_chunk` 切，`train.py:173-175`、`vpolicy.py:43-45`）、同一先验权重（`cpolicy.py:291-294`）、`A3` 全零（`:300`）下的 `ctree.marginals`（`:335`），候选 = 全部可问节点，`asker.eig` 取 argmax（`:423-425`）。`max_calls`（32 对 1）、`record_voi`（真对假）不进入第 0 步的选择；`first_level` 需要的 `order == "eig"`、`fusion == "tree"`、`plan is None`、`query_level == 0`、无 offset 模型由 `train.py:308-314` 断言保证，`vpolicy` 写死 `order="eig"`、其余取默认值（`vpolicy.py:47-48`）。
- 答案只在节点选定之后读取：`chosen` 在 `cpolicy.py:377-439` 建好，`answers[...]` 只在 `:488` 读。`run_batch` 不接收任何标签。
- 进入首问的量：先验网络输出、链、答案表（训练集答案 + 训练视频标签拟合，`train.py:256-293`）、先验权重 c（验证集缓存答案、无标签，`train.py:467-469`）。验证视频自己的答案经 c 间接进入它的首问（第 7 版原有设计），只影响验证指标；test 视频的首问不依赖它自己的任何答案。
- 实测：`runs/20261130_per_video_depth/rule/` 的回放（`vpolicy.first_questions` 的 1 次调用）与 `traj/` 的 d = 0 轨迹首个节点，HateMM 60 个 trial、HCS 60 个 trial 的验证与 test 视频 0 处不同；合成输入上 24 个视频 0 处不同，把全部答案改掉后首问不变。

### 4. `vpolicy.run`：空 `first` 是否就是贪心；`depth_nodes(T, D)` 是否就是第 7 版的首层 D；同批视频是否互相影响 — 是；是；不影响
- 空集：`first_mask[b] = np.isin(a.q, 空)` 全假（`cpolicy.py:313-314`），`:386` 的 `first_mask[b][cand].any()` 为假，候选不受限，与 `first=None` 相同。
- 首层 D：`vpolicy.py:64` 的 `set(qtree.depth_nodes(store.T[v], level[v]).tolist())` 与 `train.Evaluator.run` 的 `:176-177` 是同一表达式，其余参数相同。
- 同批：`first_mask`、`rem`、`asked_o` 都按视频下标 b 存；`ctree` 的批推断按节点 / 按视频行计算（`ctree.py:153-207`）。`cover` 分支里对 `first` 的重新赋值（`cpolicy.py:332`）只在 `cover` 非空时执行，且 `first_mask` 在此之前已算好。
- 合成检查（24 个视频、T = 3..350、随机先验 / 答案 / 答案表、`eval_chunk = 5`）：空 `first` 与 `first=None`（不同分批）问的节点完全相同，分数最大差 3.5e-18；`vpolicy.run` 在预算 1 / 2 / 3 / 4 / 5 / 8 / 12 / 16 / 32 下，每个视频问的节点等于它自己首层的 32 次同质轨迹的前 B 个，分数最大差 2.8e-17（不同分批的浮点尾差，远小于 6 位小数）。

### 5. `train.evaluate()` 的 `"per_video"` — 选择不用验证标签；各输出与混合后的 runs 一致；取轨迹前缀等于按预算 B 运行
- 选择：`level` 只由 `vpolicy.first_level(ev.store.T[v], traj[0] 的首个节点, B)` 决定（`train.py:603-606`）。`:597-598` 仍用验证标签算 `vals` 和 `dB`，但 `:601` 把 `dB` 置 `None`，`vals` 只用于 `depths` 里各固定深度的验证指标（`:616`），不进入选择。
- 输出：`val` = 混合验证 runs 在 B 的指标（`:608`、`:612`）；`test` = `test_eval("fixed<B>", at_budget(混合 test runs, B))`（`:608`、`:612`，走 `hc.write_scores` + `hc.run_evaluator`，`:581-586`）；`test_mean_calls` 按混合 runs 算（`:613`）；`depths` 含 0 与全部 2^d ≤ B 的固定深度（`:615-618`）；`tree_mode_share` = test 视频中 `level == 0` 的比例（`:621`；验证与 test 的 id 不重叠，`hier_evidence_common.py:366-368`）；`primary_runs` = 混合 test runs（`:609-610`），随后 `summary["test"]`、`metrics.json`、`test_runs`、`silent_group` 都取它（`:655-672`）；搜索目标读 `summary["test"]`（`search.py:92-100`）。
- 前缀：`plan is None` 时 `run_batch` 第 k 步的选择只依赖前 k 个答案后的状态，不依赖 `max_calls`（`budgets` 只在 `cpolicy.py:379` 作上限）；`record_erm = 0`，不消耗随机数。所以 32 次轨迹在 B 处的前缀等于 `max_calls = B` 的运行。逐视频规则的首层只取 0 或 D = floor(log2 B)，2^D ≤ B，不会出现 B < 2^level。可问节点少于 B 的视频：`scores` 每步在 `step <= len(q)` 时追加（`:346-347`），`at_budget` 取 `scores[min(B, len(eig))]`（`train.py:200-201`），与按 B 运行的 `scores[-1]` 相同。
- 实测：`replay_rule.py`（`max_calls = B` 的 `vpolicy.run`，混合批）与 `trajlib`（32 次固定深度轨迹取前缀、每个视频取自己首层）在 HateMM、HCS 各 60 个 trial × 6 个预算 × 验证 / test 上：三项指标最大差 0.0，逐视频首层 0 处不同，逐视频调用次数 0 处不同。

### 6. `replay_rule.py` — 无 bug
- 先验权重：`load_prior_weight(trial)`（`replay_rule.py:70`，`checkpoint.py:47-52` 返回 (a, b, c)，与 `prior_weight.as_tuple` 顺序相同）同时传给首问运行（`:80` 第 9 个位置参数 = `prior_weight`）和策略运行（`:90` 第 10 个位置参数 = `prior_weight`，第 11 个 = `first_nodes`）。npz 里的 `abc` 与搜索 `summary.json` 的 `prior_weight` 差 0.0。
- 加载链：`load_trial` 断言 checkpoint 的 epoch 等于 `best_epoch`，模型、答案表、链都 `strict=True` 加载并 `eval()`（`checkpoint.py:18-33`）；答案表的长度标准化用与训练相同的表达式重算（`checkpoint.py:23` 对 `train.py:258`）。180 个 trial 的配置在 `eval_table`（全为 null，所以策略用的就是训练答案表）、`answer_source`（soft_both）、`soft_levels`（8）、`text_sources`（["bert"]）、`eval_chunk`（64）、`categories`（[0]）上完全相同，与 `replay_rule.py:56-58` 写死的值一致。
- 取整：`:91` `np.round(scores[-1], 6)` 后 `:92` `hc.frame_metrics`，与 `experiments/20261110_prior_weight/stage_a_all_trials.py:123-127`、`:198` 相同。
- 对齐：指标按视频 id 的字典算（`:91-92`）；存的数组都按 `vids` 顺序（`:81-85`、`:93-95`、`:100-102`）。与 `traj/` 文件核对：视频顺序、T、标签全等，首问 [a, b) 全等，P(G) 最大差 3e-8（float32 存储）。
- 打补丁的 `policy.video_prior_nodes`（`:60-61`）：`cpolicy.py:282` 通过模块属性调用，所以取到补丁；`pri` 按视频 id 存，每个 trial 在任何运行之前 `pri.clear()` 并用该 trial 的模型重填验证 + test 全部视频（`:72-75`）；已完成的 trial 在加载之前 `continue`（`:65-66`），不会用到上一个 trial 的先验。不存在取错视频或取错 trial 的路径。

### 7. `trajlib` 与 `dump_trajectories.py` — 无 bug（逐 seed 输出的问题见 B1，已修复）
- 偏移：`dump_trajectories.py:109-110` 按 `vids` 顺序拼接每个视频长 T 的分数，`:102` 存 T，`:104` 按同一顺序拼接 gt；`trajlib.py:35-36`、`:41`、`:66` 用 T 的累加和切片。核心评测器对长度不等会报错（`scripts/duplex/frame_eval_common.py:207-209`），训练与 dump 都跑通，所以每个视频 len(gt) = T；npz 中 sum(T) = len(gt) = 分数列数已核对。
- float32 再取整：存之前已取 6 位（`dump_trajectories.py:109`），float32 对 ≤ 1 的数误差 ≤ 3e-8，读入后再取 6 位（`trajlib.py:48`）还原同一个 6 位小数；实测 `Trial.mix` 与回放（float64 直接取整）的指标差 0.0。
- `Trial.mix`（`trajlib.py:57-68`）在全部预算、全部存有的深度上与搜索存的 test 数字比较：HateMM 最大 1.1e-5；HCS 8 次调用最大 2e-5（16 / 32 次见备注 2）。
- `rule_levels`（`trajlib.py:123-133`）：从 d = 0 轨迹首个节点的 [a, b) 经 `qtree.tree(T)["index"]` 还原节点号（合成检查：(a, b) → 节点号往返一致），再调 `vpolicy.first_level`；与回放存的逐视频首层 0 处不同。`asked` 用 int16 存（`dump_trajectories.py:111`），三个语料最长视频 1000 秒，不溢出。
- 三种读数（`trajlib.py:106-120`）：S = 每个 seed 取 `ref_obj` 最大的 trial，`ref_obj` = 搜索存的 8 次调用 test AP + ROC（`eval_rules.py:99`、`summarize_rule.py:38`）；9 个 (语料, seed) 选出的 trial 号与各自 `study_summary.json` 的 best 相同，S 的 validated 行 = .723 / .898 / .826、.704 / .688 / .605、.291 / .795 / .710，与第 7 版报告数字相同。O = 每行自己的值按 AP + ROC 每 seed 取最大（`:112`）。A = 全部 trial 的均值（`:113`）。
- README 第 4 节表中 HateMM、HCS 的 rule 行与 revision 7 行（2 / 4 / 8 / 16 / 32 次）与 `summary_hatemm.json`、`summary_hateclipseg.json` 逐格一致。

## 不阻断的备注

1. `qtree.depth_nodes`（`src/qtl/qtree.py:71-78`）在树里不存在深度 D 时（D = 3 且 T ≤ 4，D = 4 且 T ≤ 8，D = 5 且 T ≤ 16）返回空集，即贪心，而不是文档串写的"更浅的全可问层"。这些视频至多有 1 / 3 / 7 个可问节点，少于 2^D ≤ B，预算内全部问完，B 处的分数不受提问顺序影响；`vpolicy.run`、`Evaluator.run`、`dump_trajectories.replay` 三处行为相同（第 7 版原有）。不改变任何数字。
2. CPU 回放与 GPU 搜索存的数字不是处处到 2e-5：HateMM 全部预算 / 深度 ≤ 1.1e-5；HCS 在 8 次调用 ≤ 2e-5，但 seed 2025 的 trial 5（d = 1，16 / 32 次）与 trial 15（d = 2，32 次）差 1.6e-4 到 6.5e-4；DeHate 1260 个 (trial, 预算, 深度) 中 46 个差 > 1e-4，最大是 seed 3407 trial 2 在 8 次调用的 AP 差 .0060（trial 6 差 .0041）。原因是 EIG 并列时 argmax 取到不同节点（两边 EIG 在 float32 精度内相等）：前 8 次内出现不同节点的视频 HateMM 100 / 12840、HCS 0 / 4740、DeHate 116 / 69060。三个语料 S 读数选中的 9 个 trial 在 8 次调用上与搜索存的数字一致到 5 位小数。README 第 3 节的 "largest difference 2e-5" 对 HCS 只在 8 次调用成立，建议写明；DeHate 的 O / A 读数里单个 trial 相对 GPU 结果可有 .006 以内的 AP 差，同一回放内各行之间的比较不受影响。
3. 首问对设备的敏感度：在搜索存的轨迹就是贪心轨迹的 trial 上（8 次调用验证选出 d = 0），GPU 搜索与 CPU 回放的首问不同的 test 视频 HateMM 1 / 1712、HCS 0 / 4661、DeHate 1 / 28775，规则判定翻转 0 个。
4. `first_level: "per_video"` 的训练与 checkpoint 选择不变：每个 epoch 的验证准则仍是贪心策略 8 次调用的 (AP + ROC) / 2（`train.py:470-475`），与第 7 版相同，不是逐视频规则的验证指标。README 第 4 节没有写这一点，开新搜索前建议补一句。本次提交里没有 `per_video` 搜索的入口与 sbatch 脚本，未审。
5. `stage_a_explore.py:50` 的 `ref_obj` 用命令行给的预算；`--budget` 不是 8 时 S 不再是第 7 版选中的 trial（`eval_rules.py:99`、`summarize_rule.py:38` 固定用 8）。
6. `readings` 返回的 `S_trials` / `O_trials` 按 seed2025、seed234、seed3407 排列，不是 234 / 2025 / 3407（B1 的根源）。`summarize_rule.py` 现在同时写出 `seeds_of_trials`；`eval_rules.py:119-120` 写进 `rules_<corpus>.json` 的 `S_trials` / `O_trials` 和 `stage_a_explore.py:58` 打印的 trial 列表仍不带 seed 名，引用时按这个顺序读。
7. `S_std` / `O_std` 用 `np.std` 默认的总体标准差（除以 3，`trajlib.py:114`、`:118`）；若按规则 14(b) 当作 seed 标准差引用，需写明或改成与此前报告相同的口径。
8. `tree_mode_share` 在预算 0、1 恒为 1.0（D = 0，全部视频首层 0），没有可问节点的视频也计入树模式（`train.py:621`、`replay_rule.py:99`）；只在预算 ≥ 2 时有含义。
9. `replay_rule.py` 的验证指标用取整到 6 位的分数（`:91-92`），`train.py` 的验证指标用未取整分数（`:597`、`:608`）；验证指标在 `per_video` 下只作报告与 `validation_selected` 的参考，test 两边都是 6 位。
10. `eval_rules.py` 的 `rule_min<l>`、`rule_leaf<l>`、`rule_d5`（`:52-60`）是 test 轨迹上的探索变体，读了 test 标签；写进 README 时按规则 10 记为 developmental。`sweep_cap`（`trajlib.py:147-153`）按 floor(T / 2^k) ≥ l 取最深层，与"该层全部窗口不短于 l 秒"一致。
