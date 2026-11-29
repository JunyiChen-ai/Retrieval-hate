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
