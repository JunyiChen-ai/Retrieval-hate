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
  row's own best trial per seed by (test AP + test ROC) / 2 among these checkpoints (not a rule-7 search value: the
  trials' hyper-parameters were proposed by TPE from revision 7's objective); (A) the mean over the 60 trials and
  the paired differences. The S trials were selected by revision 7's own objective, which favours the depth it used
  on them (HateMM d = 3, HCS d = 0, DeHate d = 2 / 1 / 2).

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
(`runs/20261130_per_video_depth/traj/`). Against the searches' stored test numbers (GPU) the CPU replays agree
within 2e-5 on the nine test-selected trials and on HateMM everywhere; on HCS three (trial, budget, depth) cases at
16 / 32 calls differ by up to 6.5e-4 and on DeHate 46 of 1260 cases by more than 1e-4 (largest AP .0060, seed 3407
trial 2; ties in the EIG argmax, `REVIEW_RULE6.md` remark 2). Artifacts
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
   on the long HateMM videos raises their own AP / ROC by .009 but lowers the corpus's pooled ROC (in the 128-180 s
   bin the greedy tree is ahead of the level by .012 / .016). Rules d = f(T) (`eval_rules.py`: nearest window
   length `round<l>`, minimum window length `floor<l>`, complete level unless its windows exceed l seconds
   `cover<l>`; 22 rules, `runs/20261130_per_video_depth/rules/rules_<corpus>.json`). In the A reading the best of
   them (round12; floor8 = cover16) are within .005 AP of the better fixed depth on both corpora (HateMM .692 /
   .877 / .784 and .689 / .875 / .784 against the level's .692 / .882 / .804; HCS .680 / .664 / .600 and .682 /
   .666 / .601 against the tree's .685 / .665 / .600) but lose .005-.007 ROC and .020 within on HateMM. In the S
   reading they lose .003-.009 AP and .010-.012 ROC on HateMM (.720 / .888 / .807, .714 / .886 / .806) and
   .017-.018 AP on HCS (.686 / .672 / .603, .687 / .673 / .601). Rules that follow the tree on HCS in A (round6,
   round8, floor4, floor6, cover12: HCS A .686-.688) lose .007-.016 AP and .04-.05 within on HateMM in A.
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
   16 % hateful, median P(G) .00); delta >= 4 videos are 75-95 % hateful with median P(G) .93-.97.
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
greedy tree spends its calls on short disjoint nodes from those on which it descends through nested coarse nodes.
What the numbers support: on HCS the tree is ahead on the first group (delta >= 5) and the level is equal on the
second in AP / ROC (A -.001 / -.001, S -.003 / -.006) with within .009 higher; on HateMM the level is ahead on the
second group, and the first group is 2 % of the videos, too few to compare.

## 4. The rule (fixed on 2026-11-30 before any DeHate trajectory was read)

For a video v and a budget of B calls, with D = floor(log2 B):
- n*_v = the queryable node with the largest expected information gain before any answer, under the video's
  weighted prior (c s_t, c phi_n, g), the tree and the answer model: the first question of the greedy policy.
  l*_v = its length in seconds, delta_v = its tree depth.
- **Tree mode** when n*_v is a leaf of the question tree (l*_v < 2 x F_FRAMES = 8 s: its halves cannot both be
  asked) and lies below the level the budget can sweep (delta_v > D): the greedy EIG policy of revisions 2-6.
- **Sweep mode** otherwise: the 2^D equal windows of depth D first (EIG order, fallback on short videos as in
  revision 7), then the greedy policy.

Nothing is fitted, and no label and no corpus identity enters; the decision uses the prior network's outputs for
that video, c, the tree and the answer model. The leaf condition is an absolute threshold of 8 s tied to the
tree's existing constant F_FRAMES = 4; its form was chosen on the HateMM / HCS test results (sensitivity to the
threshold: section 8). Reading of the mode: the model's first question tells whether its uncertainty about the video is at the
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
  A -.010 / -.007 / -.007 (the complete level of 32 windows is ahead in the corpus numbers).
- This table was computed with the depth of the first question rounded from its length; the final numbers with the
  exact tree depth (`qtl.vpolicy.first_level`) are in section 6 and differ by at most .001.
- Sensitivity, not the rule: tree mode when delta >= 5 instead of l* < 8 s (63 % of HCS instead of 54 %) gives HCS
  S .701 / .682 / .620, O .699 / .690 / .615, A .684 / .664 / .609 at 8 calls and the same HateMM numbers.

How the rule was reached (rule 10): families tried on the HateMM / HCS test trajectories before it - length rules
(27), P(G) thresholds (5), first-question depth thresholds k = 0..5 and two variants that replace the greedy tree by
a partial finer level. The leaf condition replaces "delta >= 5" by a statement in seconds (it equals delta >= 5
only for 128 <= T < 256; it is delta >= 6 for T >= 256 and delta >= 4 for 64 <= T < 128); it was chosen for being
tied to an existing constant, not for the better number (the delta >= 5 form is .007 AP higher on HCS in S).

**Held-out check: DeHate.** The rule above is evaluated on the 60 DeHate checkpoints without change. Read as in
section 1 (A1, A2 with tolerance .005 on AP / ROC in each reading; within reported).

(DeHate was read at 06:53, after the commit that fixed the rule at 06:47 and before the proposal review, which
asked for a longer pre-registration, came back. The check below is read against the short statement above.)

## 5. Held-out check on DeHate: not passed

Trajectories: uoa-lab1 CPU, 06:01-06:50, 60 checkpoints, copied to the main machine. 8 calls, S | O | A:

| row | DeHate |
|---|---|
| fixed 0 (greedy tree) | .283 / .795 / .704 \| .283 / .795 / .704 \| .252 / .781 / .684 |
| fixed 1 | .289 / .795 / .705 \| .291 / .795 / .696 \| .256 / .781 / .685 |
| fixed 2 | .290 / .795 / .712 \| .290 / .795 / .712 \| .254 / .781 / .685 |
| fixed 3 (8 equal windows) | .281 / .792 / .719 \| .286 / .787 / .704 \| .252 / .776 / .696 |
| validated (revision 7; d = 2 / 1 / 2 on the selected trials) | .291 / .795 / .710 \| .291 / .795 / .710 \| .254 / .781 / .685 |
| the rule | .279 / .792 / .719 \| .285 / .787 / .704 \| .252 / .776 / .696 |

- **The rule puts 99.7 % of the DeHate test videos in sweep mode** (first question: the root in 91 %), so on DeHate it
  is the 8-equal-windows row. Against revision 7: S -.012 / -.003 / +.010, O -.007 / -.008 / -.005, A -.002 / -.005
  / +.011. **A2 is not met on DeHate in S and O** (AP and ROC more than .005 below); in A it is at the tolerance.
- Where the level loses on DeHate (`traj`, 20 trials, the videos of a length bin scored alone): 32-64 s videos,
  whose 8 equal windows are 4-8 s long: .211 / .706 / .732 against .220-.225 / .734 / .687 for d = 0..2. In the
  other bins the four depths are within .015 AP, except the 59 videos of 256 s or more (.254-.279).
- The four fixed depths differ by at most .004 AP and .005 ROC over all trials on DeHate. Revision 7's lead of .008
  AP in S over every fixed depth on the same trials comes from taking, per trial, the depth chosen on validation
  on trials that were selected by that same objective.

## 6. Result on the three corpora, 8 calls (specification deliverable 2)

`summarize_rule.py` -> `runs/20261130_per_video_depth/summary_<corpus>.json`, `summary_all.json`, log
`summary.out`. The rule's numbers were produced twice: from the stored fixed-depth trajectories, and by the rule's
own code path (`replay_rule.py` -> `vpolicy.run`; uoa-lab3 HateMM / HCS 06:50-06:59, uoa-lab1 DeHate 06:51-07:11,
copied to `runs/20261130_per_video_depth/rule/`): 1080 (trial, budget) pairs, largest difference 0.

Per seed (234; 2025; 3407), on the revision-7 test-selected checkpoints (S):

| row | HateMM | HCS | DeHate |
|---|---|---|---|
| fixed 0 | .681 / .881 / .818; .707 / .893 / .806; .691 / .894 / .793 | .708 / .679 / .617; .701 / .685 / .598; .702 / .699 / .601 | .279 / .797 / .703; .279 / .794 / .703; .290 / .792 / .705 |
| fixed 3 | .724 / .897 / .834; .722 / .896 / .824; .722 / .899 / .821 | .680 / .652 / .622; .676 / .664 / .598; .682 / .670 / .609 | .271 / .794 / .728; .274 / .792 / .718; .297 / .789 / .712 |
| validated (revision 7) | .724 / .897 / .834; .722 / .896 / .824; .722 / .899 / .821 | .708 / .679 / .617; .701 / .685 / .598; .702 / .699 / .601 | .287 / .797 / .712; .283 / .795 / .706; .304 / .793 / .711 |
| the rule | .724 / .897 / .834; .722 / .896 / .824; .722 / .899 / .821 | .684 / .655 / .634; .695 / .681 / .603; .704 / .695 / .625 | .271 / .794 / .728; .276 / .792 / .718; .290 / .789 / .712 |

3-seed means, S | O | A (standard deviations over the three seeds, population form, of the rule in S: HateMM
.001 / .001 / .006, HCS .008 / .016 / .013, DeHate .008 / .002 / .006):

| row | HateMM | HCS | DeHate | mean of the three corpora |
|---|---|---|---|---|
| fixed 0 | .693 / .889 / .806 \| .707 / .890 / .760 \| .674 / .881 / .776 | .704 / .688 / .605 \| .704 / .688 / .605 \| .685 / .665 / .600 | .283 / .795 / .704 \| .283 / .795 / .704 \| .252 / .781 / .684 | .560 / .791 / .705 \| .564 / .791 / .690 \| .537 / .776 / .687 |
| fixed 3 | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .882 / .804 | .680 / .662 / .610 \| .680 / .666 / .607 \| .668 / .649 / .605 | .281 / .792 / .719 \| .286 / .787 / .704 \| .252 / .776 / .696 | .561 / .784 / .718 \| .563 / .784 / .712 \| .537 / .769 / .702 |
| validated (revision 7) | .723 / .898 / .826 \| .723 / .898 / .826 \| .691 / .882 / .798 | .704 / .688 / .605 \| .704 / .688 / .605 \| .685 / .665 / .600 | .291 / .795 / .710 \| .291 / .795 / .710 \| .254 / .781 / .685 | .573 / .793 / .714 \| .573 / .793 / .714 \| .543 / .776 / .694 |
| **the rule** | .723 / .898 / .826 \| .723 / .898 / .826 \| .692 / .882 / .800 | .694 / .677 / .621 \| .700 / .684 / .623 \| .683 / .662 / .608 | .279 / .792 / .719 \| .285 / .787 / .704 \| .252 / .776 / .696 | .565 / .789 / .722 \| .569 / .790 / .718 \| .542 / .773 / .701 |
| rule minus revision 7 | .000 / .000 / .000 \| same \| +.002 / .000 / +.002 | -.009 / -.011 / +.015 \| -.004 / -.003 / +.018 \| -.001 / -.003 / +.007 | -.012 / -.003 / +.010 \| -.007 / -.008 / -.005 \| -.002 / -.005 / +.011 | -.007 / -.005 / +.008 \| -.004 / -.004 / +.004 \| -.001 / -.003 / +.007 |

Reading fixed in section 1:
- **A1, first clause: met for AP, not for ROC.** The three-corpus mean AP is above both fixed rows in every reading
  (+.004 to +.006); the mean ROC is above the fixed-3 row (+.004 to +.006) and .001-.002 below the fixed-0 row.
- **A1, second clause: not met on HCS in S** (AP .009 below the greedy tree on the revision-7 checkpoints); met in O
  (-.004) and A (-.001), and on HateMM and DeHate in every reading.
- **A2: met on HateMM** (equal to revision 7; 1.6 % of the videos in tree mode). **Not met on HCS in S** (-.009 /
  -.011); met in O (-.004 / -.003) and A (-.001 / -.003). **Not met on DeHate in S and O** (section 5). Within is
  +.015 / +.018 / +.007 on HCS, +.010 / -.005 / +.011 on DeHate.
- So the rule does not reach "equal to or above revision 7 on the three corpora". What it gives without any label:
  the corpus-level outcome of revision 7's validated choice on HateMM (everything at the level) and most of it on
  HCS (the tree's advantage over the level, +.015 / +.015 in S and A), with a loss of .002-.012 AP on DeHate, where
  revision 7 chose depths 1-2 that the rule does not have.

## 7. Which videos are in tree mode, and the other budgets (A3, A4)

8 calls, all trials (`summary_<corpus>.json` `tree_mode_8_calls`):

| | HateMM | HCS | DeHate |
|---|---|---|---|
| share of test videos in tree mode | .016 | .544 | .003 |
| among hateful videos / the others | .035 / .004 | .584 / .268 | .008 / .001 |
| median prior P(G = 1), tree / sweep videos | .98 / .10 | .97 / .93 | .93 / .23 |
| hateful share, tree / sweep videos | .86 / .39 | .94 / .80 | .63 / .20 |
| median length, tree / sweep videos | 130 s / 117 s | 235 s / 251 s | 140 s / 65 s |
| tree-mode share by prior P(G) in [0, .1) / [.1, .5) / [.5, .9) / [.9, 1] | .00 / .00 / .01 / .07 | .10 / .02 / .40 / .64 | .00 / .00 / .00 / .15 |
| tree-mode share by length < 32 / 32-64 / 64-128 / 128-256 / >= 256 s | .00 / .01 / .03 / .02 / .00 | - / - / - / .61 / .42 | .00 / .00 / .00 / .01 / .00 |

- The mode follows the model's belief that the video is hateful (tree mode needs a confident prior: median P(G)
  .93-.98) and a video long enough to have leaf questions below level 3 (64 s); it is not a length rule (HateMM
  videos of HCS's length, 28 % of HateMM, are 0-3.5 % in tree mode, `REVIEW_RULE4.md` section 3) and it varies
  inside HCS (per checkpoint the share runs from .01 to .97).
- **Per-video variation exists on HCS only.** On HateMM and DeHate the rule is the level for 98-99.7 % of the
  videos, so nothing is routed inside DeHate; the specification's expectation of a gain from per-video routing
  inside DeHate is not fulfilled.

Other budgets, the rule \| revision 7, S reading (O and A: `summary.out`); tree-mode share of the rule:

| calls | HateMM | HCS | DeHate | tree-mode share HateMM / HCS / DeHate |
|---|---|---|---|---|
| 1 | .670 / .869 / .769 \| the same | .663 / .649 / .604 \| the same | .254 / .752 / .668 \| the same | every policy is the greedy one |
| 2 | .691 / .881 / .795 \| .690 / .881 / .793 | .672 / .657 / .604 \| .677 / .666 / .610 | .272 / .769 / .678 \| .277 / .769 / .678 | .04 / .54 / .00 |
| 4 | .713 / .893 / .824 \| .713 / .893 / .824 | .684 / .676 / .614 \| .686 / .678 / .615 | .282 / .787 / .701 \| .286 / .785 / .691 | .02 / .54 / .00 |
| 8 | .723 / .898 / .826 \| .723 / .898 / .826 | .694 / .677 / .621 \| .704 / .688 / .605 | .279 / .792 / .719 \| .291 / .795 / .710 | .02 / .54 / .00 |
| 16 | .718 / .895 / .806 \| .718 / .895 / .806 | .710 / .694 / .638 \| .709 / .686 / .619 | .274 / .792 / .725 \| .280 / .800 / .728 | .01 / .54 / .00 |
| 32 | .723 / .890 / .809 \| .723 / .890 / .809 | .725 / .707 / .660 \| .733 / .709 / .662 | .271 / .784 / .730 \| .274 / .800 / .740 | .00 / .30 / .00 |

- HateMM: equal to revision 7 at every budget. HCS: AP, ROC and within rise with every doubling of the calls;
  against revision 7 the largest deficits are 2 calls (-.005 / -.009), 8 calls (-.009 / -.011) and 32 calls
  (-.008 / -.002); 16 calls +.001 / +.007 / +.018. DeHate: AP is highest at 4 calls and falls by .011 to 32 calls
  (revision 7: highest at 8, falls by .017); at 16 and 32 calls the rule's ROC is .008 and .016 below revision 7,
  because the complete levels of 16 and 32 windows are worse than the tree on DeHate (A: -.010 and -.017 ROC).
- A4 (monotone, well-behaved): holds on HCS; on HateMM and DeHate the rule has the shape of revision 7's own curve
  (flat or falling after 8 calls), with a larger ROC loss on DeHate at 16 and 32 calls.

## 8. Controls, sensitivity, and a variant that was not adopted

`eval_rules.py` (rules `rule_rev`, `rule_rand`, `rule_major`, `rule_thr<l>`, `rule_min<l>`, `rule_leaf<l>`,
`rule_d5`; `runs/20261130_per_video_depth/rules/rules_<corpus>.json`, log `eval_rules_b8.out`), 8 calls. All of
these read test labels (developmental).

Controls asked for by the proposal review (HCS, S | O | A; on HateMM and DeHate they coincide with the rule because
almost every video is in sweep mode):

| HCS | S | O | A |
|---|---|---|---|
| the rule | .694 / .677 / .621 | .700 / .684 / .623 | .683 / .662 / .608 |
| same number of tree-mode videos, chosen at random | .681 / .662 / .603 | .692 / .683 / .605 | .677 / .658 / .602 |
| every video takes the checkpoint's majority mode | .680 / .662 / .610 | .697 / .679 / .600 | .677 / .658 / .604 |
| the two modes exchanged | .686 / .668 / .594 | .692 / .669 / .618 | .667 / .649 / .598 |

- The rule's assignment is better than a random one of the same size by .006 / .004 in A (.013 / .015 in S) and
  than the exchanged one by .016 / .013 in A. HCS test has 79 videos, 69 hateful.

Leaf threshold l in "first question shorter than l seconds" (the rule: 8), S reading:

| l | HateMM | HCS | DeHate | tree-mode share HCS |
|---|---|---|---|---|
| 7 | .723 / .898 / .826 | .687 / .671 / .619 | .278 / .792 / .719 | .46 |
| 8 | .723 / .898 / .826 | .694 / .677 / .621 | .279 / .792 / .719 | .54 |
| 9 | .722 / .898 / .826 | .699 / .679 / .625 | .279 / .792 / .719 | .59 |
| 12 | .723 / .898 / .826 | .702 / .683 / .620 | .277 / .792 / .719 | .65 |
| 16 | .715 / .897 / .820 | .700 / .680 / .610 | .277 / .792 / .719 | .74 |

- On HCS the result moves with the threshold (.687 to .702 AP between 7 and 12 s); HateMM is unchanged up to 12 s
  and loses .008 AP at 16 s. A threshold of 12 s would bring HCS within .002 / .005 of revision 7 in S; it has no
  derivation and was not adopted.

Variant read after DeHate, not adopted: the sweep level capped at the deepest level whose windows are all at least
8 s long (`rule_min8`; aimed at the 32-64 s DeHate videos of section 5). 8 calls, S | O | A: HateMM .723 / .898 /
.831 | .723 / .898 / .835 | .693 / .883 / .805; HCS unchanged; DeHate .282 / .794 / .708 | .287 / .790 / .695 |
.254 / .779 / .687 (against revision 7: S -.009 / -.001, O -.004 / -.005, A .000 / -.002). At 32 calls it lowers
HateMM (S .708 / .888 / .800 against .723 / .890 / .809) and HCS (.717 / .696 / .651 against .725 / .707 / .660)
and raises DeHate ROC (.794 against .784). It trades the corpora at 32 calls and was found on the corpus that was
meant to be the held-out check.

## 9. What is and is not claimed; status

- Claimed: a label-free per-video rule (no validation labels, no corpus identity, one configuration) that decides
  between the complete level and the greedy tree from the model's own first question; on the revision-7
  checkpoints it reproduces revision 7 on HateMM, is within .004 AP / ROC of it on HCS in O and A, and is .009-.012
  AP below it on HCS and DeHate on revision 7's own test-selected checkpoints.
- Not claimed: that it matches or exceeds revision 7 on the three corpora (sections 5, 6); that it routes videos
  inside DeHate (section 7); that it is a novelty mechanism. Under rule 14(g) it cannot be one on these numbers:
  removing it in either direction costs at least .01 AP or ROC on one corpus only (all-tree: HateMM +.030 / +.008
  in S; all-sweep: HCS +.015 / +.015), `REVIEW_RULE4.md` section 4.
- What the code does besides the rule (`train.py` `first_level: "per_video"`): the checkpoint is still chosen by
  the greedy policy's validation criterion; the stopping rules still read the d = 0 trajectory; D depends on the
  budget, so a video's trajectories at two budgets are not nested (as with revision 7's validated d). There is no
  search entry for `per_video` yet; every number here is a replay on checkpoints trained and selected for
  revision 7.
- Reviews: rule 4 GO (`REVIEW_RULE4.md`: 29 searches, no hateful / harmful video work with a per-video query
  schedule; closest outside the task: DIG arXiv 2512.04000 and VideoBrain arXiv 2602.04094 (per-sample switch
  between uniform sampling and query-aware selection), Kaspi et al. arXiv 1611.08959 (search with
  measurement-dependent noise), informative Dorfman screening, Liu et al. arXiv 1611.04212 (exhaustive against
  hierarchical beam search); its required wording changes are in sections 1, 3, 4 and here). Rule 6 PASS
  (`REVIEW_RULE6.md`: no bug in `vpolicy.py`, `train.py`, the replays or the readers; one bug in the per-seed
  lines of `summarize_rule.py`, fixed before any per-seed number was written here; remarks 1-10 non-blocking).
- Why a label-free per-video rule stops short of revision 7 here (sections 3, 5): which way of asking is better
  inside a hateful video depends on how reliable the answers of short nodes are on that corpus, and the answer
  table, fitted without per-second labels, does not see it; revision 7's validation choice reads it from labels.
- The method of record stays revision 7 (`research-wiki/method_framework.html` unchanged) until the user decides.
  Open: (1) adopt the rule in place of the validated d, accepting the differences of section 6, or keep revision 7;
  (2) whether to run the rule-7 search with `first_level: "per_video"` (about 5 + 2 + 28 GPU hours for the three
  corpora, the wall times of the revision-7 search jobs).
