# Adaptive querying policy against Uniform and One-shot (2026-12-12)

Goal set by the user: with the same probabilistic tree, backbone and call budget, the adaptive policy should beat
Uniform + Tree and One-shot EIG clearly and consistently on pooled AP, pooled ROC and within-video AUC (W-AUC) on
HateMM, HateClipSeg and DeHate. Target: at K = 8 on every corpus above both baselines on all three metrics by >= 1.0
(3-seed mean, three seeds agreeing or bootstrap interval excluding 0), not below them at K = 4 and 16, and not more
than 0.3 below current HALT at K = 8.

**Result: the target is not met, and the diagnosis says a change of the question policy alone cannot meet it.** No
retraining, no GPU, no VLM call was made; everything is a CPU replay of the revision-7 checkpoints on the cached
answers (`runs/20261110_prior_weight/search_first_level/<corpus>/seed<s>/trial<k>`), test split. Host: uoa-lab1
(`sc474397`), single-thread processes, at most 8 at a time. Mechanism hypothesis: none (measurement and policy replays).
Test labels are used to measure and, in the rows marked "labels", by diagnostic oracles; no candidate policy reads them.

## 1. Files and how to rerun

- `ap_common.py` trial sets (O, V, all 60), score storage; `policies.py` every policy (registry `REG`); `replay.py`
  one (trial, policy) replay; `diagnose.py` Phase 1; `ap_tables.py` screen / final tables and bootstrap;
  `ap_tables_diag.py` diagnosis tables; `launch/run_lab1.sh`; `REVIEW_RULE6.md`.
- Checkpoint loading, `cpolicy.run_batch` batching and the evaluation (`hc.frame_metrics`, scores rounded to 6
  decimals) are imported from `../controls/common.py`; Uniform and One-shot are the controls' definitions
  (`../controls/run_controls.py`). `src/qtl/cpolicy.py` was not changed. The replayed HALT row equals the controls' and
  the paper's numbers (72.7 / 89.8 / 79.7, 70.9 / 70.0 / 60.9, 30.5 / 78.6 / 69.2 on the O trials).
- Rerun on uoa-lab1 from the repository root (`R=runs/20261212_halt_revision/adaptive_policy`,
  `L=experiments/20261212_halt_revision/adaptive_policy/launch/run_lab1.sh`):
  - `TAG=diag JOBS="hatemm:234,2025,3407 hateclipseg:234,2025,3407 dehate:234,2025,3407" setsid nohup bash $L diagnose.py > $R/launch_diag.out 2>&1 &`
  - `TAG=oracle setsid nohup bash $L replay.py --sets O --policies oracle_state oracle_state_wave oracle_state_emp oracle_part halt_probe oracle_ll oracle_auc oracle_ll_wave > $R/launch_oracle.out 2>&1 &`
  - `TAG=screen setsid nohup bash $L replay.py --sets O V --policies <names> > $R/launch_screen.out 2>&1 &`
  - `TAG=all60 setsid nohup bash $L replay.py --sets ALL --policies halt oneshot uniform switch_post2 halt_stop oneshot_stop > $R/launch_all60.out 2>&1 &`
  - tables: `python .../ap_tables_diag.py`, `python .../ap_tables.py screen`, `python .../ap_tables.py final --cand halt --extra switch_post2 halt_stop oneshot_stop --boot 1000 --corpora <corpus> --out tables_final_halt_<corpus>` (one process per corpus; 300 resamples on DeHate).
- Outputs: `runs/20261212_halt_revision/adaptive_policy/<corpus>/seed<s>_trial<k>__<policy>.json` (evaluator metrics at
  K = 4, 8, 16, mean calls), `.npz` (stored scores; on uoa-lab1 only), `diag/<corpus>.json`, `tables_diag.md`,
  `tables_screen.md`, `tables_final_<policy>.md` / `.json`, logs and pid files `log_*.log`, `run_*.pid`, `launch_*.pid`.

## 2. Phase 1: diagnosis (O trials, test, K = 8, 3-seed means; full tables in `tables_diag.md`)

Corpora: HateMM 214 test videos (85 hateful, mean length 137 s, hateful share of a hateful video .61); HateClipSeg 79
(69 hateful, 238 s, .60); DeHate 1151 (234 hateful, 96 s, .40, median .25).

**A. Which nodes are asked.**

| corpus | videos | policy | node length (s) | coverage of the video | asked nodes per covered second | nested share | asks the whole video |
|---|---|---|---|---|---|---|---|
| HateMM | hateful | HALT / One-shot / Uniform | 16.1 / 23.8 / 18.3 | .62 / .64 / 1.00 | 1.45 / 1.68 / 1.00 | .32 / .37 / 0 | .21 / .32 / 0 |
| HateMM | non-hateful | HALT / One-shot / Uniform | 41.2 / 40.1 / 17.3 | .95 / .94 / 1.00 | 2.44 / 2.45 / 1.00 | .85 / .84 / 0 | .64 / .64 / .02 |
| HateClipSeg | hateful | HALT / One-shot / Uniform | 7.7 / 9.1 / 29.9 | .20 / .21 / 1.00 | 1.05 / 1.08 / 1.00 | .04 / .04 / 0 | .02 / .03 / 0 |
| DeHate | hateful | HALT / One-shot / Uniform | 33.9 / 41.4 / 15.0 | .97 / .99 / 1.00 | 2.33 / 2.75 / 1.00 | .88 / .92 / 0 | .58 / .79 / 0 |
| DeHate | non-hateful | HALT / One-shot / Uniform | 33.7 / 34.6 / 12.6 | 1.00 / 1.00 / 1.00 | 2.75 / 2.80 / 1.00 | .96 / .96 / 0 | .86 / .89 / .02 |

HALT and One-shot ask almost the same kind of nodes. In hateful HateMM videos HALT leaves 38% of the seconds without
any answer and spends a third of its calls on nested nodes; in hateful HateClipSeg videos its eight nodes of about 8 s
cover 20% of a 4-minute video; on DeHate it asks the whole video and large nested nodes (88-96% nested). Uniform
covers every second exactly once.

**B. Where Uniform wins W-AUC.** Per-video AUC of hateful videos, HALT - Uniform: HateMM by length tercile
-0.9 / -1.4 / -5.7 (longest videos), by hateful fraction -5.1 (fraction .20) / -0.6 / -2.4; DeHate by length
-1.9 / +0.7 / -2.0, by fraction -1.9 (fraction .07) / +0.1 / -1.4; HateClipSeg by length -5.5 / +2.9 / +4.6. Uniform
is better in 47% / 46% of the hateful HateMM / DeHate videos, HALT in 33% / 34%. The loss is where the video is long
or the hate is a small part of it, i.e. where uncovered or coarsely covered seconds matter.

**C. How often feedback changes the choice.** The share of videos whose question differs from One-shot's grows from
0 at the first call to .85 / .97 / .62 at the eighth (HateMM / HateClipSeg / DeHate); set overlap .73 / .48 / .87. On
the videos with a different set (150 of 214, 77 of 79, 551 of 1151): HALT 74.2 / 89.3 / 78.6 vs One-shot
72.8 / 88.0 / 79.1; 71.1 / 69.4 / 61.0 vs 69.7 / 68.4 / 60.9; 34.7 / 78.6 / 67.7 vs 33.8 / 78.3 / 67.0. Per hateful
video the AUC is better with HALT in 45% / 50% / 45% and with One-shot in 51% / 50% / 38%; P(G = 1) is closer to the
video label with HALT in 50% / 49% / 51% of the differing videos. The different choices are a coin flip per video.

**D. How informative the answers are.**
- Label-based (all cached answers of test videos): the answer level separates nodes with and without hate inside a
  hateful video with AUC .68 / .78 / .77 / .85 for nodes of 4-8 / 8-16 / 16-32 / 32-64 s on HateMM, .62 / .64 / .66 /
  .60 on HateClipSeg, .65 / .64 / .64 / .60 on DeHate. 51-87% (HateMM), 28-78% (HateClipSeg), 37-79% (DeHate) of the
  level variance lies between videos: the answers of one video move together.
- The checkpoints' answer table has two states (a hate-free node of a hateful video answers like a node of a
  non-hateful video). The real answers have three: mean level at 16-32 s for non-hateful video / hateful video
  hate-free node / node with hate = 2.62 / 4.06 / 5.97 (HateMM), 2.81 / 3.76 / 4.92 (HateClipSeg), 3.77 / 4.88 / 5.79
  (DeHate), against the model's 2.66 / 2.66 / 6.16, 2.48 / 2.48 / 5.25, 3.60 / 3.60 / 4.49.
- Model-based: one answer moves logit P(G = 1) by 1.08 falling to 0.40 (HateMM, calls 1 to 8), about 0.46
  (HateClipSeg), 0.43 to 0.23 (DeHate); the within-video posterior inside the asked node by 1.04 / 0.93 / 0.16 logits
  and outside it by 0.26 / 0.10 / 0.04. On DeHate an answer hardly moves the within-video posterior at all.

**E. What the score rewards.** When P(G = 1) < .5, 27-43% of the chosen node's score comes from the seconds outside
the node (the video-state term) and the node is long (.30-.41 of the video); when P(G = 1) > .8 the outside share is
.01 and the node is short (.08 of the video on HateMM, .02 on HateClipSeg). The chain count 1 + (L - 1) r (r = .03-.05)
values a 32 s node only about 1.8 times a 4 s node, so in a video believed hateful the policy asks short nodes and
does not cover the video.

**F. Probe and oracle references (labels).**

Probe on HALT's trajectory: for every candidate at every step the cached answer was added and the change of the label
log-likelihood and of the per-video AUC measured.

| corpus | videos | Spearman(HALT score, realised gain) | AUC change x100: HALT's choice / mean over all candidates / best candidate |
|---|---|---|---|
| HateMM | hateful / non-hateful | .01 / .51 | +0.6 / +0.7 / +11.1 |
| HateClipSeg | hateful / non-hateful | .02 / .21 | +0.2 / +0.3 / +15.7 |
| DeHate | hateful / non-hateful | -.03 / .34 | +0.4 / +0.5 / +9.7 |

In hateful videos the score has no rank relation with what an answer does to the localisation, and HALT's question
improves the per-video AUC as much as the average candidate. The score predicts realised gains only in non-hateful
videos (video state).

Oracle rows, K = 8, AP / ROC / W-AUC (K = 4 and 16 in `tables_diag.md`):

| policy (all read labels) | HateMM | HateClipSeg | DeHate |
|---|---|---|---|
| Uniform (no labels) | 71.7 / 89.6 / 82.4 | 67.3 / 66.1 / 60.2 | 28.3 / 78.4 / 70.3 |
| One-shot (no labels) | 71.4 / 88.6 / 80.1 | 69.4 / 69.0 / 60.7 | 29.7 / 78.5 / 68.7 |
| HALT (no labels) | 72.7 / 89.8 / 79.7 | 70.9 / 70.0 / 60.9 | 30.5 / 78.6 / 69.2 |
| `oracle_state`: knows every node's true state, plans with the checkpoint's answer table (expected label log-likelihood), greedy | 70.9 / 88.6 / 77.4 | 66.2 / 66.4 / 58.0 | 24.3 / 77.8 / 65.8 |
| `oracle_state_wave`: the same with the wave rule | 72.7 / 89.7 / 80.3 | 67.3 / 66.8 / 59.3 | 25.8 / 78.6 / 71.3 |
| `oracle_state_emp`: the same, answers expected from the empirical three-state test distribution | 71.8 / 88.8 / 80.8 | 65.3 / 65.8 / 59.6 | 28.0 / 78.8 / 69.6 |
| `oracle_part`: hateful videos get the K disjoint windows that are most label-pure (borders on the label borders), others HALT | 71.1 / 89.9 / 79.6 | 66.8 / 66.7 / 60.0 | 26.7 / 78.5 / 72.7 |
| `oracle_ll`: greedy on the realised label log-likelihood (reads unasked answers) | 93.1 / 97.3 / 91.9 | 88.9 / 88.9 / 84.6 | 68.8 / 94.0 / 80.3 |
| `oracle_auc`: greedy on the realised per-video AUC | 87.5 / 95.4 / 95.8 | 80.1 / 81.6 / 91.7 | 53.5 / 90.2 / 88.8 |

Reading: (1) an adaptive policy can at best learn the node states from the answers. A designer that already knows
them and plans with the model does not beat HALT on AP or ROC on any corpus and gains W-AUC only on DeHate (+2.1) at
the price of 4.7 AP; with the empirically correct answer distribution it is no better. (2) Knowing where the label
borders are and asking label-pure windows is below Uniform's equal windows on HateMM (W 79.6 vs 82.4) and equal on
HateClipSeg; it gains W-AUC on DeHate (72.7) and loses 3.8 AP there. (3) The only oracles with large gains are the
ones that read the answers before choosing, i.e. that pick the favourable noise. The headroom of adaptivity at K = 8
that does not require foreseeing the answers is about zero for AP / ROC and, for W-AUC, only what covering the video
gives (Uniform). Largest ROC of any answer-blind design at K = 8: HateMM 89.9, DeHate 78.8; the target needs 90.6 and
79.5.

**Why Uniform wins W-AUC and why feedback adds little, in short.** W-AUC is decided by how many seconds of a hateful
video receive an answer of comparable scale: Uniform gives every second one answer from an equal window; HALT, once it
believes the video hateful, asks short nodes that leave 38% (HateMM) of the seconds at the prior, and on DeHate asks
nested large nodes whose answers barely move the within-video posterior. Feedback adds little because the realised
effect of an answer on localisation is unrelated to its expected information (Spearman about 0): the answers carry a
video-wide component (half or more of their variance) and a hate-free-node behaviour that the two-state table does not
describe, so the posterior after a few answers is not a better guide to the next question than the prior was. Feedback
helps where the model is right, the video state: that is the 0.9-1.5 AP over One-shot.

## 3. Phase 2: candidate policies (all replays; tree, backbone, checkpoints, answers, posterior unchanged)

Screen on the O and V trials (6 checkpoints per corpus), K = 4 / 8 / 16; full table with calls and seed signs:
`tables_screen.md`. K = 8, O trials, AP / ROC / W-AUC; mean calls equal HALT's (7.63 / 8.00 / 7.26) unless given;
Uniform 7.14 / 8.00 / 6.56.

| policy (`policies.py` name) | definition | HateMM | HateClipSeg | DeHate |
|---|---|---|---|---|
| Uniform | | 71.7 / 89.6 / 82.4 | 67.3 / 66.1 / 60.2 | 28.3 / 78.4 / 70.3 |
| One-shot | | 71.4 / 88.6 / 80.1 | 69.4 / 69.0 / 60.7 | 29.7 / 78.5 / 68.7 |
| HALT | | 72.7 / 89.8 / 79.7 | 70.9 / 70.0 / 60.9 | 30.5 / 78.6 / 69.2 |
| `u_state` | video-state information I(o; G) only | 70.6 / 89.4 / 81.7 | 67.3 / 66.6 / 59.7 | 29.8 / 78.6 / 68.4 |
| `u_loc_sum` | localisation given G = 1, sum over the node's seconds | 71.0 / 88.5 / 81.9 | 67.9 / 66.5 / 60.1 | 26.1 / 77.6 / 69.7 |
| `u_loc_neff` | the same with the chain count | 67.9 / 85.8 / 76.7 | 69.5 / 68.1 / 60.0 | 25.2 / 75.8 / 69.9 |
| `u_sep_sum` | I(o; G) x T + P(G) x localisation sum | 71.5 / 89.5 / 81.5 | 68.1 / 67.2 / 60.7 | 29.5 / 78.6 / 68.5 |
| `u_sep_neff` | the same with chain counts | 71.6 / 89.6 / 80.0 | 69.6 / 68.0 / 60.7 | 30.2 / 78.7 / 68.6 |
| `u_halt_sum` | HALT's entropies, plain sum (count L) | 71.2 / 89.5 / 82.0 | 68.2 / 67.1 / 60.4 | 29.4 / 78.7 / 69.0 |
| `u_pow50`, `u_pow75` | count L^0.5, L^0.75 | 72.0 / 89.8 / 80.2, 71.5 / 89.6 / 81.0 | 69.5 / 68.1 / 61.0, 68.6 / 67.3 / 61.3 | not run |
| `spread_wave` | expected ranking gain (`order="spread"`) | 71.6 / 89.7 / 81.3 | 68.4 / 67.6 / 61.2 | not run |
| `halt_plan` | non-myopic: remaining calls planned as the best disjoint set (`plan="disjoint"`) | 71.9 / 89.3 / 78.7 | 70.3 / 69.1 / 60.6 | 28.3 / 78.2 / 70.4 |
| `u_*_disjoint` | the sum utilities with the same plan | 71.0-71.4 / 88.7-89.1 / 79.7-81.8 | 67.5-68.3 / 66.4-66.8 / 60.3-61.2 | 25.4-28.4 / 77.2-78.0 / 69.7-70.2 |
| `look2` | two-step lookahead on the 4 best candidates, exact posterior per answer bin (K = 4, 8 only) | 71.1 / 88.5 / 78.9 | 70.3 / 69.1 / 61.0 | not run |
| `cover_halt`, `cover_loc` | K disjoint nodes that cover the video, chosen with feedback | 71.9 / 89.0 / 80.4, 70.3 / 88.7 / 80.6 | 68.0 / 66.7 / 58.2, 67.7 / 66.4 / 60.6 | 27.1 / 77.6 / 69.5, 27.8 / 77.9 / 70.3 |
| `halfcover` | K/2 equal windows, then HALT | 71.2 / 89.7 / 81.3 | 68.7 / 67.6 / 58.9 | 30.1 / 78.6 / 68.8 |
| `switch_prior` | equal windows if prior P(G) >= .5, else HALT | 71.6 / 89.2 / 81.8 | 67.9 / 66.8 / 60.0 | 28.6 / 78.4 / 69.4 |
| `switch_post1/2/3` | HALT for 1 / 2 / 3 calls; then, if P(G given answers) >= .5, the equal windows the remaining calls can cover, else HALT | 72.1 / 89.6 / 80.1, 72.6 / 89.8 / 81.2, 72.2 / 89.7 / 80.4 | 69.4 / 68.2 / 60.2, 69.2 / 68.4 / 59.4, 69.5 / 68.7 / 59.9 | 29.5 / 78.6 / 68.8, 29.8 / 78.6 / 68.4, not run |
| `halt_kish`, `oneshot_kish` | inference side: m1's `kish:0.5` discount | 72.6 / 89.6 / 80.4, 71.3 / 88.5 / 80.6 | 70.7 / 69.7 / 60.8, 69.2 / 68.7 / 60.6 | 28.9 / 77.6 / 68.7, 28.6 / 77.4 / 68.3 |
| `halt_stop` (per-video calls vary) | stop when the asked question's score < tau; tau from validation videos (no labels) so that their mean is K; calls 7.62 / 7.35 / 7.96 | 72.9 / 89.5 / 78.7 | 69.9 / 68.0 / 61.2 | 30.8 / 79.3 / 69.9 |
| `oneshot_stop` (per-video calls vary) | the same rule on One-shot's initial scores; calls 8.53 / 6.82 / 7.92 | 72.2 / 88.2 / 79.9 | 70.1 / 68.1 / 61.6 | 28.8 / 78.7 / 69.4 |

DeHate V-trial rows of round 1 are incomplete (the run was stopped to keep within 8 CPU threads); `u_pow*`,
`spread_wave`, `switch_post3`, `look2` were not run on DeHate after they failed on the other two corpora.

Findings of the screen:
- No candidate is above both baselines on all three metrics on all corpora, on the O or on the V trials. On
  HateClipSeg HALT itself is the best row on AP and ROC and nothing exceeds its W-AUC by more than 0.7.
- The candidates lie on one trade-off: every change that raises W-AUC on HateMM toward Uniform's (sum counts, covers,
  switches: 80.4-82.0) lowers AP / ROC there by 0.1-1.7 and lowers AP / ROC on HateClipSeg by 1.4-3.6, because the
  long windows that cover a HateMM video are uninformative on HateClipSeg (88% of 32-64 s windows of a hateful video
  contain hate). The earlier study on revision 6 (`experiments/20261109_tree_within/README.md`, fifteen policies)
  found the same line.
- Non-myopic selection (`halt_plan`, `look2`) is not better than greedy; consistent with the probe (the expected
  values that planning optimises do not predict realised gains).
- The closest to "not worse than HALT anywhere" on HateMM is `switch_post2` (-0.1 / 0.0 / +1.5 vs HALT on O;
  +0.2 / +0.2 / +1.8 on V) but it is -1.6 / -1.6 / -1.5 on HateClipSeg (O).
- Reallocation (`halt_stop`): DeHate O +0.3 / +0.7 / +0.6 vs HALT, HateMM +0.2 / -0.3 / -1.0, HateClipSeg
  -1.0 / -2.0 / +0.2: not consistent.
- On the validation-selected HateMM trials HALT is below One-shot on AP (64.6 vs 66.2) and ROC (86.3 vs 86.7): the
  lead over One-shot on the O trials is partly the selection of the O trials for HALT.

## 4. Final comparison under the three protocols

All 60 trials (20 per seed) were replayed for HALT, One-shot, Uniform, `switch_post2`, `halt_stop`, `oneshot_stop`.
No candidate survived the screen as better than HALT on every corpus, so the "adaptive" row of the comparison is HALT
itself (`cpolicy.run_batch(order="frame_eig_chain", plan="wave")`); `switch_post2` and `halt_stop` are the two
candidates carried along. Protocols: (i) per seed, each policy's own best trial of 20 by test (AP + ROC) / 2 at K = 8;
(ii) validation-selected trials; (iii) the fixed O trials. AP / ROC / W-AUC x100, 3-seed means, mean calls in
brackets. Per-seed values, K = 4 and 16 differences and all rows: `tables_final_halt_<corpus>.md` (bootstrap: 1000
resamples of test videos, 300 on DeHate, at K = 8 only), `tables_final_noboot.md`.

| corpus | protocol | policy | K = 4 | K = 8 | K = 16 |
|---|---|---|---|---|---|
| HateMM | (i) | HALT | 69.8 / 87.8 / 79.7 (3.94) | 72.7 / 89.8 / 79.7 (7.63) | 72.8 / 89.7 / 79.2 (14.11) |
| HateMM | (i) | Uniform | 71.3 / 89.3 / 82.2 (3.86) | 72.3 / 89.8 / 82.7 (7.14) | 71.8 / 89.5 / 80.3 (12.52) |
| HateMM | (i) | One-shot | 71.5 / 88.5 / 79.7 (3.94) | 72.4 / 88.9 / 79.8 (7.63) | 72.7 / 89.1 / 80.0 (14.11) |
| HateMM | (i) | `switch_post2` | 71.0 / 88.4 / 79.4 (3.94) | 72.9 / 89.7 / 81.2 (7.63) | 72.4 / 89.6 / 81.5 (14.11) |
| HateMM | (i) | `halt_stop` | 71.9 / 88.8 / 78.7 (4.05) | 72.9 / 89.6 / 78.5 (7.71) | 71.7 / 89.2 / 79.6 (15.40) |
| HateMM | (ii) | HALT | 63.8 / 85.7 / 71.5 | 64.6 / 86.3 / 70.7 | 65.9 / 86.8 / 72.2 |
| HateMM | (ii) | Uniform | 63.2 / 85.0 / 73.7 | 64.4 / 85.6 / 74.5 | 66.2 / 85.9 / 74.1 |
| HateMM | (ii) | One-shot | 64.8 / 85.7 / 72.0 | 66.2 / 86.7 / 71.6 | 66.6 / 86.9 / 73.0 |
| HateMM | (ii) | `switch_post2` | 64.0 / 85.7 / 71.7 | 64.7 / 86.5 / 72.4 | 65.2 / 86.7 / 72.4 |
| HateMM | (ii) | `halt_stop` | 63.8 / 84.8 / 70.0 (3.93) | 65.0 / 85.6 / 71.5 (7.48) | 67.1 / 86.7 / 72.7 (16.08) |
| HateMM | (iii) | HALT | 69.8 / 87.8 / 79.7 | 72.7 / 89.8 / 79.7 | 72.8 / 89.7 / 79.2 |
| HateMM | (iii) | Uniform | 70.8 / 89.1 / 81.9 | 71.7 / 89.6 / 82.4 | 71.4 / 89.4 / 80.0 |
| HateMM | (iii) | One-shot | 69.9 / 87.7 / 80.0 | 71.4 / 88.6 / 80.1 | 72.6 / 89.1 / 80.4 |
| HateMM | (iii) | `switch_post2` | 70.6 / 88.4 / 79.5 | 72.6 / 89.8 / 81.2 | 72.0 / 89.6 / 80.8 |
| HateMM | (iii) | `halt_stop` | 72.3 / 88.9 / 79.2 (4.05) | 72.9 / 89.5 / 78.7 (7.62) | 71.7 / 89.3 / 79.3 (15.38) |
| HateClipSeg | (i) | HALT | 69.0 / 68.6 / 59.9 (4.00) | 70.9 / 70.0 / 60.9 (8.00) | 72.0 / 71.7 / 63.6 (16.00) |
| HateClipSeg | (i) | Uniform | 66.8 / 66.2 / 58.8 | 68.0 / 66.6 / 60.7 | 70.2 / 68.2 / 63.6 |
| HateClipSeg | (i) | One-shot | 68.3 / 68.0 / 62.2 | 69.9 / 69.1 / 61.5 | 71.6 / 70.1 / 61.4 |
| HateClipSeg | (i) | `switch_post2` | 69.1 / 69.2 / 58.9 | 69.6 / 69.4 / 59.0 | 69.7 / 68.8 / 61.8 |
| HateClipSeg | (i) | `halt_stop` | 69.7 / 68.0 / 62.2 (3.86) | 71.9 / 69.6 / 63.8 (8.03) | 72.5 / 70.4 / 63.2 (16.07) |
| HateClipSeg | (ii) | HALT | 68.6 / 67.7 / 60.9 | 70.1 / 67.8 / 62.1 | 71.6 / 69.3 / 62.7 |
| HateClipSeg | (ii) | Uniform | 65.5 / 64.8 / 60.6 | 67.4 / 65.4 / 61.7 | 70.6 / 67.6 / 64.0 |
| HateClipSeg | (ii) | One-shot | 67.2 / 66.3 / 62.2 | 68.7 / 66.9 / 60.9 | 69.9 / 68.1 / 61.4 |
| HateClipSeg | (ii) | `switch_post2` | 67.8 / 67.0 / 60.8 | 68.7 / 66.6 / 60.8 | 70.7 / 68.4 / 62.9 |
| HateClipSeg | (ii) | `halt_stop` | 67.1 / 64.8 / 62.3 (3.76) | 69.2 / 66.1 / 62.3 (7.58) | 70.8 / 67.5 / 61.9 (15.35) |
| HateClipSeg | (iii) | HALT | 69.0 / 68.6 / 59.9 | 70.9 / 70.0 / 60.9 | 72.0 / 71.7 / 63.6 |
| HateClipSeg | (iii) | Uniform | 67.0 / 66.5 / 58.6 | 67.3 / 66.1 / 60.2 | 69.5 / 67.8 / 63.4 |
| HateClipSeg | (iii) | One-shot | 68.3 / 68.4 / 60.6 | 69.4 / 69.0 / 60.7 | 71.4 / 70.1 / 60.9 |
| HateClipSeg | (iii) | `switch_post2` | 68.4 / 67.9 / 60.1 | 69.2 / 68.4 / 59.4 | 69.3 / 68.2 / 61.3 |
| HateClipSeg | (iii) | `halt_stop` | 69.6 / 68.2 / 61.4 (3.35) | 69.9 / 68.0 / 61.2 (7.35) | 70.6 / 69.0 / 62.5 (15.95) |
| DeHate | (i) | HALT | 29.7 / 77.1 / 67.3 (3.88) | 30.5 / 78.6 / 69.2 (7.26) | 29.2 / 79.5 / 71.1 (13.00) |
| DeHate | (i) | Uniform | 28.5 / 78.7 / 70.1 (3.71) | 28.3 / 79.2 / 71.9 (6.56) | 28.6 / 79.0 / 72.9 (10.66) |
| DeHate | (i) | One-shot | 29.5 / 77.3 / 68.1 | 29.6 / 78.6 / 69.5 | 28.9 / 79.4 / 71.0 |
| DeHate | (i) | `switch_post2` | 29.7 / 77.1 / 67.1 | 29.8 / 78.6 / 68.4 | 29.1 / 79.5 / 71.2 |
| DeHate | (i) | `halt_stop` | 31.0 / 78.5 / 68.3 (4.08) | 30.8 / 79.3 / 69.9 (7.96) | 28.6 / 79.5 / 71.5 (15.63) |
| DeHate | (ii) | HALT | 25.4 / 77.7 / 67.2 | 26.5 / 79.0 / 68.9 | 25.5 / 79.6 / 70.9 |
| DeHate | (ii) | Uniform | 26.2 / 78.3 / 68.2 | 26.3 / 79.0 / 70.0 | 27.0 / 78.9 / 71.1 |
| DeHate | (ii) | One-shot | 25.4 / 77.8 / 67.1 | 25.5 / 78.9 / 68.8 | 25.6 / 79.7 / 70.6 |
| DeHate | (ii) | `switch_post2` | 25.7 / 77.8 / 67.0 | 26.5 / 79.0 / 68.8 | 26.3 / 79.7 / 70.9 |
| DeHate | (ii) | `halt_stop` | 27.0 / 79.0 / 67.8 (4.04) | 26.1 / 79.6 / 69.7 (8.00) | 25.4 / 79.4 / 71.1 (15.66) |
| DeHate | (iii) | HALT | 29.7 / 77.1 / 67.3 | 30.5 / 78.6 / 69.2 | 29.2 / 79.5 / 71.1 |
| DeHate | (iii) | Uniform | 28.1 / 77.4 / 68.5 | 28.3 / 78.4 / 70.3 | 28.8 / 78.4 / 71.3 |
| DeHate | (iii) | One-shot | 29.6 / 77.1 / 67.4 | 29.7 / 78.5 / 68.7 | 28.9 / 79.4 / 70.8 |
| DeHate | (iii) | `switch_post2` | 29.7 / 77.1 / 67.1 | 29.8 / 78.6 / 68.4 | 29.1 / 79.5 / 71.2 |
| DeHate | (iii) | `halt_stop` | 31.0 / 78.5 / 68.3 (4.08) | 30.8 / 79.3 / 69.9 (7.96) | 28.6 / 79.5 / 71.5 (15.63) |

Calls not given equal the row above with the same policy family: HALT, One-shot and `switch_post2` use 3.94 / 7.63 /
14.11 (HateMM), 4 / 8 / 16 (HateClipSeg), 3.88 / 7.26 / 13.00 (DeHate); Uniform 3.86 / 7.14 / 12.52, 4 / 8 / 16,
3.71 / 6.56 / 10.66.

HALT minus baseline at K = 8, 3-seed mean [95% paired bootstrap interval] (seeds with a positive difference):

| corpus | protocol | against | AP | ROC | W-AUC |
|---|---|---|---|---|---|
| HateMM | (i) | Uniform | +0.5 [-3.2, +4.0] (2/3) | -0.0 [-1.4, +1.4] (1/3) | -3.0 [-5.8, -0.4] (0/3) |
| HateMM | (i) | One-shot | +0.3 [-1.4, +2.2] (1/3) | +0.9 [-0.0, +2.0] (3/3) | -0.1 [-1.8, +1.8] (1/3) |
| HateMM | (ii) | Uniform | +0.2 [-1.9, +2.0] (2/3) | +0.7 [-0.4, +2.0] (2/3) | -3.8 [-6.5, -1.4] (0/3) |
| HateMM | (ii) | One-shot | -1.7 [-3.0, -0.5] (0/3) | -0.4 [-1.0, +0.1] (0/3) | -0.9 [-2.2, +0.4] (0/3) |
| HateMM | (iii) | Uniform | +1.0 [-2.7, +4.4] (3/3) | +0.2 [-1.2, +1.7] (2/3) | -2.7 [-5.6, -0.2] (0/3) |
| HateMM | (iii) | One-shot | +1.3 [-0.8, +4.2] (2/3) | +1.2 [-0.2, +3.2] (3/3) | -0.4 [-2.2, +1.8] (1/3) |
| HateClipSeg | (i) | Uniform | +2.9 [+0.4, +5.6] (3/3) | +3.4 [+0.3, +6.5] (3/3) | +0.2 [-3.8, +4.1] (1/3) |
| HateClipSeg | (i) | One-shot | +0.9 [-0.9, +3.1] (3/3) | +0.8 [-0.8, +2.5] (2/3) | -0.6 [-2.9, +1.4] (0/3) |
| HateClipSeg | (ii) | Uniform | +2.8 [-0.5, +6.1] (3/3) | +2.4 [-1.1, +6.2] (3/3) | +0.4 [-3.2, +4.1] (2/3) |
| HateClipSeg | (ii) | One-shot | +1.4 [-0.8, +3.6] (3/3) | +0.9 [-1.7, +3.1] (3/3) | +1.1 [-1.0, +3.2] (2/3) |
| HateClipSeg | (iii) | Uniform | +3.6 [+1.3, +6.1] (3/3) | +3.9 [+0.8, +7.1] (3/3) | +0.7 [-3.2, +4.7] (3/3) |
| HateClipSeg | (iii) | One-shot | +1.5 [+0.3, +3.1] (3/3) | +1.0 [-0.2, +2.3] (2/3) | +0.2 [-2.1, +2.2] (1/3) |
| DeHate | (i) | Uniform | +2.2 [-0.9, +5.4] (3/3) | -0.5 [-1.8, +0.8] (1/3) | -2.7 [-4.3, -0.9] (0/3) |
| DeHate | (i) | One-shot | +1.0 [-0.5, +2.5] (3/3) | +0.0 [-0.4, +0.4] (2/3) | -0.2 [-1.1, +0.8] (2/3) |
| DeHate | (ii) | Uniform | +0.2 [-1.3, +1.8] (2/3) | +0.0 [-1.1, +1.2] (2/3) | -1.1 [-2.8, +0.5] (0/3) |
| DeHate | (ii) | One-shot | +1.0 [-0.0, +2.3] (3/3) | +0.1 [-0.1, +0.5] (1/3) | +0.1 [-0.7, +1.2] (2/3) |
| DeHate | (iii) | Uniform | +2.3 [+0.2, +4.4] (3/3) | +0.3 [-0.6, +1.4] (3/3) | -1.0 [-2.3, +0.2] (0/3) |
| DeHate | (iii) | One-shot | +0.9 [-0.2, +2.0] (3/3) | +0.2 [-0.1, +0.5] (3/3) | +0.5 [-0.3, +1.4] (3/3) |

Target check (>= 1.0 over both baselines on a metric at K = 8, with 3 seeds agreeing or the interval excluding 0):

| corpus | protocol (i) | protocol (ii) | protocol (iii) |
|---|---|---|---|
| HateMM | none of AP, ROC, W-AUC | none (HALT below One-shot on all three, AP interval excludes 0) | none (AP +1.0 vs Uniform 3/3 but +1.3 vs One-shot only 2/3; ROC +0.2 vs Uniform; W-AUC -2.7) |
| HateClipSeg | none (AP +2.9, ROC +3.4 vs Uniform, but +0.9 / +0.8 vs One-shot; W-AUC -0.6 vs One-shot) | AP only (+2.8 / +1.4, 3/3 seeds against both); ROC +0.9 vs One-shot; W-AUC +0.4 / +1.1 with 2/3 seeds | AP only (+3.6 / +1.5, 3/3 against both); ROC +1.0 vs One-shot with 2/3 seeds and interval including 0; W-AUC +0.7 / +0.2 |
| DeHate | AP only (+2.2 / +1.0, 3/3 against both; the +1.0 is at the threshold); ROC -0.5, W-AUC -2.7 vs Uniform | none (AP +0.2 vs Uniform) | none (AP +0.9 vs One-shot; W-AUC -1.0 vs Uniform) |

The target is met on one metric (AP) on HateClipSeg under (ii) and (iii) and on DeHate under (i), and on no corpus
for all three metrics. Against Uniform, HALT's W-AUC is lower on HateMM under every protocol with intervals that
exclude 0 (-3.0, -3.8, -2.7) and on DeHate (-2.7, -1.1, -1.0; interval excludes 0 under (i)). At K = 4 HALT is below
Uniform on all three metrics on HateMM under (i) and (iii). When every policy gets its own best trial (protocol (i)),
HALT's AP / ROC lead over the baselines on HateMM shrinks to +0.5 / 0.0 (Uniform) and +0.3 / +0.9 (One-shot).

The two candidates do not change the verdict: `switch_post2` raises HateMM W-AUC by 1.5-1.8 over HALT with AP / ROC
within 0.2, still 1.2-2.1 below Uniform, and lowers all three metrics on HateClipSeg under (i) and (iii)
(-1.3 / -0.6 / -1.9 and -1.7 / -1.6 / -1.5); `halt_stop` is +1.0 / -0.4 / +2.9 vs HALT on HateClipSeg under (i) but
-1.0 / -2.0 / +0.3 under (iii) and -0.9 / -1.7 / +0.2 under (ii), i.e. its gain is a trial-selection effect.

**Best policy.** No tested policy is better than the current one across corpora; the recommended definition stays
HALT: at each call, for every unasked node n of the K-budget tree compute, from the current exact posterior,
score(n) = N_eff(L_n) x mean over seconds t in n of I(o_n; s_t) + N_eff(T - L_n) x mean over seconds t outside n of
I(o_n; s_t), with N_eff(L) = 1 + (L - 1) r and r the chain's switch rate; ask the highest-scoring node that is not
nested with a node already asked in the current wave; update the posterior with the cached answer; repeat K times.

## 5. Conclusion, what blocks the target, caveats

- Target check and the best policy: end of section 4. The target is not met on any corpus for all three metrics.
- What blocks it (numbers above): (a) in hateful videos HALT's score has rank correlation .01 / .02 / -.03 with the
  realised localisation gain of an answer, and a designer who knows every node's true state and plans with the model
  does not beat HALT (section 2 F); (b) answer-blind designs top out at ROC 89.9 (HateMM) and 78.8 (DeHate) at K = 8,
  below the 90.6 and 79.5 the target needs, and at W-AUC 60.0-61.3 on HateClipSeg against the needed 61.9; (c) the
  window scale that buys W-AUC on HateMM costs AP / ROC on HateClipSeg, and the model's information values do not tell
  the two cases apart.
- What kind of change would be needed (not started): an answer model that describes the real answers - three states
  (hate-free nodes of hateful videos answer between the two current states) and a per-video component shared by a
  video's answers - so that expected gains predict realised ones; training the prior and the answer table with the
  policy in the loop; or questions whose answers carry location (which part of the window) instead of "any hate in
  this window", since with 60% hateful seconds most covering windows contain hate.
- Caveats: all numbers are test numbers on checkpoints from a test-targeted search (developmental evidence). O and V
  trials were selected under HALT. Uniform asks fewer calls on short videos (HateMM 7.14 vs 7.63, DeHate 6.56 vs
  7.26). `halt_stop` / `oneshot_stop` have varying per-video calls and a test mean that is not exactly K. Protocol (i)
  bootstrap intervals are conditional on the selected trials. `look2` uses its lookahead also at the last call of a
  budget. Table E would mis-average if a P(G) bin were empty for a seed (review note 5). During an import check
  `controls/summarize.py` was executed once by mistake on uoa-lab2 and rewrote
  `runs/20261212_halt_revision/controls/summary.json` and `e5_reliability.json`; a `diff` against the uoa-lab3
  originals shows no difference.
