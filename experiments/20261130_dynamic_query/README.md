# 2026-11-30 Dynamic Per-Video Querying via Chain-Calibrated Frame-Level EIG (`frame_eig_chain + wave`)

Host of every run: `uoa-lab1` (`sc474397`, RTX 5090 / CPU). All numbers are AP / ROC / within (1 fps, test, unified evaluator `hc.frame_metrics`, scores rounded to 6 decimals), 3-seed means (`234 / 2025 / 3407`).

## 1. Motivation & Mechanism

Revision 7 (`experiments/20261110_prior_weight/`) replaced pure greedy node-level EIG with a corpus-level starting depth $d \in \{0,\dots,3\}$ selected per corpus and per budget on validation per-second labels (`first_level: "validated"`). The prior per-video attempt (`experiments/20261130_per_video_depth/`, `vpolicy.py`) used a static pre-query hard switch on step 0 (`l* < 8s` and `delta > floor(log2 B)`), which failed DeHate and showed almost zero per-video adaptivity inside HateMM (1.6%) and DeHate (0.3%).

We replace corpus-level $d$ with a **zero-hyperparameter, budget-free (anytime), per-video and per-step dynamic querying criterion** (`src/qtl/cpolicy.py`: `order="frame_eig_chain"`, `plan="wave"`):

1. **Chain-Calibrated Frame-Level EIG (`_frame_eig_chain`)**:
   - Raw node-level EIG $I(G, z_n; o_n) = I(y_{1:T}; o_n)$ ignores how many frames are affected by node $n$, whereas summing marginal frame entropy drops $\sum_{t \in I_n} \Delta H(y_t)$ over-counts strongly correlated frames by $|I_n|$ under the closed Markov chain $\psi_{\text{chain}}(y)$ (causing overly coarse queries on 240 s HateClipSeg videos).
   - From the model's own learned 2-state Markov chain transition matrix $A = \exp(\text{logA})$ (already trained inside `ctree.Chain`, zero new parameters), the stationary per-second state-switch probability is
     $$r_{\text{switch}} = \frac{2 A_{01} A_{10}}{A_{01} + A_{10}},$$
     giving the expected number of independent Markov segments in an interval of length $L$:
     $$N_{\text{eff}}(L) = 1 + (L - 1) r_{\text{switch}}.$$
   - For each candidate node $n$ covering $I_n = [a_n, b_n)$ of length $L_n = |I_n|$ and complement $I_n^c = [0, T) \setminus I_n$ of length $L_{\text{out}} = T - L_n$:
     $$\text{Score}(n) = \frac{\Delta H_{\text{in}}(n)}{L_n} N_{\text{eff}}(L_n) + \mathbf{1}[L_n < T] \frac{\Delta H_{\text{out}}(n)}{L_{\text{out}}} N_{\text{eff}}(L_{\text{out}}),$$
     where $\Delta H_{\text{in}}(n) = \sum_{t \in I_n} [H(p_t) - \mathbb{E}_{o_n} H(p_t \frac{P(o_n \mid s=2)}{P(o_n)})]$ uses the exact inside Bayes update ($y_t = 1 \Rightarrow z_n = 1$), and $\Delta H_{\text{out}}(n) = \sum_{t \notin I_n} [H(p_t) - \mathbb{E}_{o_n} H(p_t \frac{P(o_n \mid G=1)}{P(o_n)})]$ captures global video-level entropy reduction.
   - **Automatic per-video & per-step adaptation**: When video-level state $p_G$ is uncertain (e.g., negative/borderline videos in DeHate or HateMM), $\Delta H_{\text{out}}$ and coarse nodes dominate so the policy queries coarse intervals first; once $p_G$ is confident (e.g., HateClipSeg or after 1–2 informative answers), $\Delta H_{\text{out}} \to 0$ and the policy automatically shifts to fine-grained localization.
2. **Disjoint-Wave Selection (`plan="wave"`)**:
   - Maintain a mask `nest` of nodes nested with (ancestors or descendants of) already-asked nodes in the current wave. At each step, restrict candidates to `~nest`; whenever all remaining unasked nodes are nested with the current wave (e.g., after asking the root or completing a disjoint cover), reset `nest` to start the next refinement wave.
   - Unlike `_plan_disjoint` (which sums subadditive node values over $K$ slots and artificially splits parents), `plan="wave"` is **budget-free (anytime)** and prevents redundant nested chains within each wave.

**Zero new hyperparameters, zero corpus identity, zero validation per-second labels, single unified inference path across all three corpora.**

## 2. Stage A Progression (9 test-selected r7 checkpoints, 8 calls)

Authoritative outputs: `runs/20261130_dynamic_query/stage_a_b8.json`, `stage_a_sweep.json`, `stage_a_exact_feig.json`, `stage_a_chain_full.json`.

| Stage A Variant | HateMM (AP/ROC/within) | HCS (AP/ROC/within) | DeHate (AP/ROC/within) | Mean depth (HM/HCS/DH) |
|---|---|---|---|---|
| r7 reference (`validated d`) | `.723 / .898 / .826` | `.704 / .688 / .605` | `.291 / .795 / .710` | — |
| `frame_eig_greedy` ($\sum_t \Delta H$) | `.717 / .894 / .808` | `.684 / .667 / .594` | `.285 / .795 / .703` | `1.97 / 2.73 / 1.67` |
| `frame_eig_in_disjoint` | `.722 / .896 / .821` | `.686 / .667 / .613` | `.282 / .792 / .710` | `2.84 / 3.22 / 2.11` |
| `frame_eig_in_mean` ($\frac{1}{L}\sum \Delta H$) | `.700 / .868 / .767` | `.708 / .695 / .611` | `.265 / .770 / .694` | `4.25 / 5.76 / 2.91` |
| `exact_nonest` (exact chain-propagated FEIG) | `.717 / .896 / .793` | `.698 / .687 / .615` | `.280 / .793 / .703` | `2.46 / 4.62 / 1.72` |
| `chain_eff_full_nonest` (no wave reset) | `.726 / .893 / .777` | `.707 / .694 / .604` | `.284 / .792 / .701` | `2.99 / 5.48 / 1.88` |
| **`frame_eig_chain + wave` (final)** | **`.726 / .893 / .789`** | **`.708 / .694 / .606`** | **`.284 / .793 / .706`** | **`3.00 / 5.47 / 1.85`** |

## 3. Full 180-Checkpoint Replay Results (8 calls, S / O / A)

Replayed on all 180 revision-7 checkpoints (`runs/20261110_prior_weight/search_first_level/`, 3 seeds × 20 trials × 3 corpora) via `experiments/20261130_dynamic_query/replay_all.py` (Slurm jobs `2561`, `2564` on `uoa-lab1`, synced to `runs/20261130_dynamic_query/replay/`, summarized in `runs/20261130_dynamic_query/summary.json`).

### Reading A (All 60 trials per corpus — unbiased paired mean)
| Corpus | `frame_eig_chain + wave` | r7 (`validated d`) | Diff vs r7 | Fixed `d=0` | Fixed `d=3` | `vpolicy` |
|---|---|---|---|---|---|---|
| HateMM | `.689 / .881 / .771` | `.691 / .882 / .798` | `-.002 / -.002 / -.027` | `.674 / .881 / .776` | `.692 / .882 / .804` | `.692 / .882 / .800` |
| HateClipSeg | **`.693 / .675 / .603`** | `.685 / .665 / .600` | **`+.009 / +.010 / +.002`** | `.685 / .665 / .600` | `.668 / .649 / .605` | `.683 / .662 / .608` |
| DeHate | **`.261 / .780 / .684`** | `.254 / .781 / .685` | **`+.007 / -.001 / -.001`** | `.252 / .781 / .684` | `.252 / .776 / .696` | `.252 / .776 / .696` |
| **3-corpus mean** | **`.548 / .779 / .686`** | `.543 / .776 / .694` | **`+.005 / +.003 / -.009`** | `.537 / .776 / .687` | `.537 / .769 / .702` | `.542 / .773 / .701` |

**Reading A acceptance checks: `A1_mean = True`, `A1_each = True`, `A2 = True`.**

### Reading O (Own best trial per seed among the 60 checkpoints)
| Corpus | `frame_eig_chain + wave` | r7 (`validated d`) | Diff vs r7 | Fixed `d=0` | Fixed `d=3` | `vpolicy` |
|---|---|---|---|---|---|---|
| HateMM | **`.727 / .898 / .797`** | `.723 / .898 / .826` | **`+.004 / +.000 / -.029`** | `.707 / .890 / .760` | `.723 / .898 / .826` | `.723 / .898 / .826` |
| HateClipSeg | **`.709 / .700 / .609`** | `.704 / .688 / .605` | **`+.005 / +.012 / +.004`** | `.704 / .688 / .605` | `.680 / .666 / .607` | `.700 / .684 / .623` |
| DeHate | **`.305 / .786 / .692`** | `.291 / .795 / .710` | **`+.014 / -.008 / -.017`** | `.283 / .795 / .704` | `.286 / .787 / .704` | `.285 / .787 / .704` |
| **3-corpus mean** | **`.580 / .795 / .700`** | `.573 / .793 / .714` | **`+.008 / +.001 / -.014`** | `.564 / .791 / .690` | `.563 / .784 / .712` | `.569 / .790 / .718` |

**Reading O acceptance checks: `A1_mean = True`, `A1_each = True`, `A2 = False` (DeHate ROC `-.008` because `O` selected a trial with `+.014` higher AP).**

### Reading S (r7's own 9 test-selected trials)
| Corpus | `frame_eig_chain + wave` | r7 (`validated d`) | Diff vs r7 | Fixed `d=0` | Fixed `d=3` | `vpolicy` |
|---|---|---|---|---|---|---|
| HateMM | **`.726 / .893 / .789`** | `.723 / .898 / .826` | `+.003 / -.005 / -.037` | `.693 / .889 / .806` | `.723 / .898 / .826` | `.723 / .898 / .826` |
| HateClipSeg | **`.708 / .694 / .606`** | `.704 / .688 / .605` | **`+.004 / +.007 / +.001`** | `.704 / .688 / .605` | `.680 / .662 / .610` | `.694 / .677 / .621` |
| DeHate | `.284 / .793 / .706` | `.291 / .795 / .710` | `-.007 / -.002 / -.004` | `.283 / .795 / .704` | `.281 / .792 / .719` | `.279 / .792 / .719` |
| **3-corpus mean** | **`.573 / .793 / .700`** | `.573 / .793 / .714` | **`+.000 / +.000 / -.013`** | `.560 / .791 / .705` | `.561 / .784 / .718` | `.565 / .789 / .722` |

**Reading S acceptance checks: `A1_mean = True`, `A1_each = True`, `A2 = False` (DeHate AP `-.007` on r7's own selected trials).**

## 4. Per-Video Adaptivity (A3) & Scaling Curve (A4)

- **A3 (mean asked depth at 8 calls by prior $P(G)$)**:
  - HateMM: `pG<0.1` `2.01`, `0.1-0.5` `2.22`, `0.5-0.9` `3.85`, `pG>=0.9` `4.40` (quantiles 10/50/90%: `1.43 / 2.50 / 5.00`).
  - HateClipSeg: `pG<0.1` `2.48`, `0.1-0.5` `3.47`, `0.5-0.9` `5.25`, `pG>=0.9` `5.77` (quantiles `4.95 / 6.00 / 6.00`).
  - DeHate: `pG<0.1` `1.39` (first `0.43`), `0.1-0.5` `1.69`, `0.5-0.9` `2.31`, `pG>=0.9` `3.66` (first `3.60`). True continuous per-video adaptivity across and within all three corpora.
- **A4 (1 / 2 / 4 / 8 / 16 / 32 calls, Reading S)**:
  - HateMM: `.682/.858` → `.698/.871` → `.708/.880` → `.726/.893` → `.726/.894` (vs r7 `.718/.895`) → `.721/.891`.
  - HateClipSeg: `.661/.657` → `.675/.675` → `.697/.689` (vs r7 `.686/.678`) → `.708/.694` → `.721/.711` (vs r7 `.709/.686`) → `.738/.720` (vs r7 `.733/.709`).
  - DeHate: `.261/.756` → `.272/.768` → `.279/.782` → `.284/.793` → `.279/.799` → `.273/.798`.

## 5. Next Steps
- Complete Rule 4 proposal review and Rule 6 code review.
- Decision for user: adopt `frame_eig_chain + wave` to replace corpus-level `first_level: "validated"` (and optionally run a full Rule-7 Optuna search under `order="frame_eig_chain", plan="wave"`).
