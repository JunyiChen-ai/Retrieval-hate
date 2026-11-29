# 2026-11-30 Per-video query depth (replacing the corpus-level validated first level d of revision 7)

Host of every run is named with the run. All numbers are AP / ROC / within (pooled frame AP, pooled frame ROC-AUC,
within-video macro ROC-AUC), 1 fps, test, unified evaluator core (`hc.frame_metrics`), scores rounded to 6 decimals
as in the score files of `train.py`.

## 1. Task (design specification of the user, 2026-11-30) and what is fixed before any result

Revision 7 (`experiments/20261110_prior_weight/README.md` sections 8, 10, 12) asks, for a budget of B calls, the
2^d equal windows of tree depth d first and then continues with the greedy EIG policy; d is one integer per corpus
and budget, chosen after training on the validation per-second labels (`first_level: "validated"`). The
specification asks to replace this by a rule that decides the depth, or the whole question schedule, **for every
video on its own**, at inference time.

Constraints (specification section 3):
- The decision uses only what is available for that video at inference: its length, the prior network's outputs
  (s_t, phi_n, g), the label-free prior weight c, the tree, the answer model, the answers read so far.
- Not allowed: the dataset's identity, rules tuned by hand per corpus, validation per-second labels for choosing the
  depth or the policy.
- One rule and one configuration for HateMM, HateClipSeg (HCS) and DeHate; no new per-corpus hyper-parameter.
- First on the existing revision-7 checkpoints and cached answers
  (`runs/20261110_prior_weight/search_first_level/`, seeds 234 / 2025 / 3407, 20 trials each; nothing retrained).

Rows compared on the same checkpoints, 8 calls (primary), 3-seed means:
- fixed d = 0 (greedy EIG tree), fixed d = 3 (8 equal windows first), corpus-validated d (revision 7), the new
  per-video rule.
- Three readings, as in `20261110_prior_weight` section 3: (S) the three test-selected trials of revision 7 per
  corpus (the reported revision-7 numbers: .723 / .898 / .826, .704 / .688 / .605, .291 / .795 / .710); (O) each
  row's own best trial per seed by (test AP + test ROC) / 2, the rule-7 value of a policy on these checkpoints;
  (A) the mean over the 60 trials and the paired differences.

Reading fixed before the results (specification section 4; tolerance .005 = the noise band of rule 8):
- A1: the three-corpus mean of AP and of ROC is above both fixed rows, and on no corpus is AP more than .005 below
  the better fixed row.
- A2: on every corpus AP and ROC are not more than .005 below revision 7; within is reported next to it.
- A3: the share of videos per chosen depth, per corpus and inside DeHate, and what it varies with.
- A4: the numbers at 1, 2, 4, 8, 16, 32 calls under the same rule.
- Any constant of the rule is the same number on the three corpora and is not set from test or validation labels.
  If the rule that reaches A1 / A2 needs a constant read off the test results, this is written next to the result
  and the result is developmental (rule 10).

## 2. Stage A: per-video trajectories under every fixed depth (error analysis, rule 10)

`dump_trajectories.py` (launcher `launch/run_dump_cpu.sh`): every revision-7 checkpoint is replayed on the
validation and test videos with first level d = 0..5 up to 32 calls under its stored weight c, and the per-video
scores after 0 / 1 / 2 / 4 / 8 / 16 / 32 calls, the asked nodes, their EIG and P(G) are stored
(`runs/20261130_per_video_depth/traj/<corpus>/seed<s>/trial<k>.npz`). The log gives the largest difference to the
search's own test numbers per trial. A rule that chooses d per video from quantities that do not depend on the
answers can then be evaluated by taking each video's scores from the trajectory of its d.

This stage reads test predictions and test labels to find what separates the videos on which the equal windows are
better from those on which the tree is better. What is read and what it changes in the design is recorded in
section 3.

## 3. Stage A on HateMM and HCS (2026-11-30; DeHate not read at this point)

Trajectories: uoa-lab3 CPU, 06:00-06:24, 60 + 60 checkpoints, copied to the main machine
(`runs/20261130_per_video_depth/traj/`); largest difference to the searches' stored test numbers 2e-5. Artifacts
read: the per-video test scores under first level 0..5, the asked nodes, the prior P(G), the test labels
(`stage_a_explore.py`, `eval_rules.py`, and one-off readings of the same files). 8 calls unless noted.

Fixed first level d for every video (d = 4, 5: the 8 windows of that depth with the largest EIG, asked one after
another; S | O | A):

| d | HateMM | HCS |
|---|---|---|
| 0 (greedy tree) | .693 / .889 / .806 \| .707 / .890 / .760 \| .674 / .881 / .776 | .704 / .688 / .605 \| .704 / .688 / .605 \| .685 / .665 / .600 |
| 1 | .695 / .891 / .809 \| .702 / .888 / .779 \| .673 / .882 / .778 | .689 / .672 / .588 \| .706 / .688 / .607 \| .681 / .661 / .593 |
| 2 | .705 / .896 / .812 \| .707 / .897 / .806 \| .678 / .884 / .783 | .689 / .677 / .614 \| .692 / .682 / .613 \| .672 / .654 / .601 |
| 3 (8 equal windows) | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .882 / .804 | .680 / .662 / .610 \| .680 / .666 / .607 \| .668 / .649 / .605 |
| 4 | .708 / .885 / .786 \| .711 / .889 / .764 \| .683 / .874 / .764 | .680 / .664 / .606 \| .690 / .678 / .600 \| .678 / .659 / .599 |
| 5 | .693 / .883 / .770 \| .711 / .888 / .772 \| .680 / .873 / .752 | .696 / .679 / .594 \| .705 / .695 / .607 \| .686 / .669 / .596 |
| validated (revision 7) | .723 / .898 / .826 \| .723 / .898 / .826 \| .691 / .882 / .798 | .704 / .688 / .605 \| .704 / .688 / .605 \| .685 / .665 / .600 |

Findings.
1. **The video length does not separate the two regimes.** HateMM test lengths are 15 / 45 / 118 / 191 / 350 s
   (5 / 25 / 50 / 75 / 95 %), HCS 183-297 s, so a quarter of HateMM lies in HCS's range. Inside HateMM the 8 equal
   windows are ahead of the greedy tree in the bins 64-128 s and 180-256 s alike, and a partial finer level (d = 4)
   on the long HateMM videos raises their own AP / ROC by .009 but lowers the corpus's pooled ROC. Rules d =
   f(T) (`eval_rules.py`: nearest window length `round<l>`, minimum window length `floor<l>`, complete level unless
   its windows exceed l seconds `cover<l>`): every rule that keeps HCS within .005 of the greedy tree (round6,
   round8, cover12: HCS A .686-.688 / .668-.671) loses .023-.029 AP on HateMM in S (.694-.700); every rule that
   keeps HateMM AP within .006 (round12, round13, floor12, cover20, cover24: S .717-.720, ROC .009-.010 lower)
   loses .018-.027 AP on HCS in S and .005-.012 in A.
2. **The prior P(G = 1) does not separate them either.** "8 equal windows when P(G) < theta, else the greedy tree":
   theta = .5 HateMM S .697 / .894 / .808 (65 % of the videos at the level), HCS .703 / .685 / .610; theta = .9
   HateMM .707 / .895 / .807 (80 %), HCS .699 / .681 / .610 (29 %); HateMM stays .016-.026 AP below the level.
3. **The difference sits inside the hateful videos** (diagnostic with the video label, not a rule). 8 equal windows
   on the hateful videos only and the greedy tree on the others: HateMM S .719 / .897 / .826 (A .689 / .881 /
   .804), i.e. the whole advantage of the level; the reverse assignment gives the greedy tree's numbers
   (.696 / .888 / .806). HCS: the level on the hateful videos only gives the level's numbers (.681 / .666 / .610).
4. **What the greedy tree asks first differs.** Depth delta of its first question (the node with the largest EIG
   before any answer; share of the test videos, 60 trials): HateMM delta = 0 .54, 1 .11, 2 .16, 3 .11, 4 .07, 5
   .02; HCS 0 .02, 1 .01, 2 .05, 3 .10, 4 .18, 5 .34, 6 .30. A video with delta <= 2 gets 57-77 % of its 8 greedy
   calls on nodes coarser than depth 3 (root, halves, quarters: nested questions whose answers repeat one another,
   `20261109_tree_within` section 1); with delta >= 5 it gets 1-3 %. delta = 0 videos are mostly non-hateful (HateMM
   16 % hateful, median P(G) .00); delta >= 4 videos are 84-95 % hateful with median P(G) .95-.97.
5. **Rules on delta.** "8 equal windows when delta <= k, else the greedy tree" (S | O | A):

   | k | HateMM | HCS | share at the level, HateMM / HCS |
   |---|---|---|---|
   | 2 | .705 / .895 / .805 \| .709 / .893 / .800 \| .679 / .880 / .781 | .702 / .684 / .612 \| .701 / .686 / .597 \| .684 / .663 / .603 | .81 / .08 |
   | 3 | .717 / .897 / .819 \| .718 / .898 / .790 \| .687 / .882 / .791 | .702 / .683 / .608 \| .702 / .690 / .599 \| .684 / .663 / .603 | .91 / .19 |
   | 4 | .723 / .897 / .826 \| .723 / .897 / .826 \| .693 / .882 / .801 | .701 / .682 / .620 \| .699 / .690 / .615 \| .684 / .664 / .609 | .98 / .37 |
   | 5 | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .881 / .804 | .687 / .671 / .620 \| .689 / .684 / .614 \| .678 / .660 / .609 | 1.00 / .70 |

   On HateMM the level is better for every group of videos up to delta = 4; on HCS the greedy tree is better only
   for delta >= 5 (the videos whose first question is one of the shortest nodes), and for delta <= 4 the level is as
   good (A) with within .009 higher.
6. Reference with labels (not a rule): choosing per video the depth with the smaller Brier score against the test
   labels, d in {0, 3}: HateMM A .731 / .903 / .810, HCS A .712 / .701 / .625. Per-video choices differ far more
   than the corpus-level choice of revision 7 uses.

What this says about the cause. `20261110_prior_weight` section 9 and `20261109_tree_within` section 11: inside
hateful videos the answers of short nodes are less reliable than the label-free answer table assumes (HateMM 4-8 s
nodes: table AUC .90, data .66; 16-32 s .77), and this differs by corpus. That is why complete equal windows beat
the tree's short questions on HateMM even on videos where the model starts with fine nodes, and it is not visible
in any label-free per-video quantity tested here. The first-question depth separates the videos on which the
greedy tree spends its calls on short disjoint nodes (where it is at least as good as the level on both corpora)
from those on which it descends through nested coarse nodes (where the level is better on both).

## 4. The rule (fixed on 2026-11-30 before any DeHate trajectory was read)

For a video v and a budget of B calls, with D = floor(log2 B):
- n*_v = the queryable node with the largest expected information gain before any answer, under the video's
  weighted prior (c s_t, c phi_n, g), the tree and the answer model: the first question of the greedy policy.
  l*_v = its length in seconds, delta_v = its tree depth.
- **Tree mode** when n*_v is a leaf of the question tree (l*_v < 2 x F_FRAMES = 8 s: its halves cannot both be
  asked) and lies below the level the budget can sweep (delta_v > D): the greedy EIG policy of revisions 2-6.
- **Sweep mode** otherwise: the 2^D equal windows of depth D first (EIG order, fallback on short videos as in
  revision 7), then the greedy policy.

No constant is new (F_FRAMES = 4 is the tree's existing limit for a question), nothing is fitted, no label and no
corpus identity enters; the decision uses the prior network's outputs for that video, c, the tree and the answer
model. Reading of the mode: the model's first question tells whether its uncertainty about the video is at the
scale of whole stretches (video-level or coarse: the EIG policy would walk down nested nodes, which repeats
evidence; a complete sweep of disjoint windows carries the same video-level evidence and covers every second) or
already at the finest scale (the EIG policy asks short disjoint nodes).

Before DeHate, on HateMM and HCS (S | O | A; share of videos in tree mode):

| calls | HateMM, rule | HateMM, revision 7 | HCS, rule | HCS, revision 7 | tree mode HateMM / HCS |
|---|---|---|---|---|---|
| 2 | .691 / .881 / .795 \| .694 / .884 / .796 \| .657 / .865 / .771 | .690 / .881 / .793 \| .693 / .884 / .797 \| .655 / .864 / .773 | .672 / .657 / .604 \| .683 / .677 / .603 \| .661 / .644 / .597 | .677 / .666 / .610 \| .687 / .674 / .603 \| .659 / .645 / .596 | .04 / .54 |
| 4 | .713 / .893 / .824 \| .713 / .895 / .823 \| .676 / .877 / .793 | .713 / .893 / .824 \| .713 / .895 / .823 \| .672 / .876 / .789 | .684 / .676 / .614 \| .695 / .685 / .606 \| .675 / .660 / .599 | .686 / .678 / .615 \| .687 / .682 / .609 \| .672 / .656 / .596 | .02 / .54 |
| 8 | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .882 / .800 | .723 / .898 / .826 \| .723 / .898 / .826 \| .691 / .882 / .798 | .694 / .677 / .621 \| .700 / .684 / .623 \| .683 / .662 / .608 | .704 / .688 / .605 \| .704 / .688 / .605 \| .685 / .665 / .600 | .02 / .54 |
| 16 | .718 / .895 / .806 \| .720 / .898 / .808 \| .698 / .883 / .788 | .718 / .895 / .806 \| .720 / .898 / .808 \| .699 / .884 / .789 | .710 / .694 / .638 \| .710 / .700 / .640 \| .697 / .675 / .622 | .709 / .686 / .619 \| .714 / .691 / .615 \| .697 / .672 / .616 | .01 / .54 |
| 32 | .723 / .890 / .809 \| .724 / .893 / .802 \| .706 / .880 / .784 | .723 / .890 / .809 \| .724 / .893 / .802 \| .706 / .880 / .784 | .725 / .707 / .660 \| .735 / .704 / .661 \| .716 / .691 / .653 | .733 / .709 / .662 \| .735 / .710 / .663 \| .726 / .698 / .660 | .00 / .30 |

- HateMM: equal to revision 7 at every budget (2-4 % of the videos in tree mode).
- HCS at 8 calls: O -.004 / -.004 / +.018 and A -.002 / -.003 / +.008 against revision 7; S -.010 / -.011 / +.016
  (the S trials were selected by the search for the greedy tree's value, which favours the greedy row). At 32 calls
  A -.010 / -.007 / -.007 (the complete level of 32 windows is better for every HCS video).
- Sensitivity, not the rule: tree mode when delta >= 5 instead of l* < 8 s (63 % of HCS instead of 54 %) gives HCS
  S .701 / .682 / .620, O .699 / .690 / .615, A .684 / .664 / .609 at 8 calls and the same HateMM numbers.

How the rule was reached (rule 10): families tried on the HateMM / HCS test trajectories before it - length rules
(27), P(G) thresholds (5), first-question depth thresholds k = 0..5 and two variants that replace the greedy tree by
a partial finer level. The leaf condition is the parameter-free form of "delta >= 5"; it was chosen for having no
constant, not for the better number (the delta >= 5 form is .007 AP higher on HCS in S).

**Held-out check: DeHate.** The rule above is evaluated on the 60 DeHate checkpoints without change. Read as in
section 1 (A1, A2 with tolerance .005 on AP / ROC in each reading; within reported).
