# Learned value of a query (2026-12-13)

Question (user): instead of valuing a candidate question through the hand-designed probabilistic model (expected
entropy reduction), can a small scorer learn how much a question improves the final localisation, from the VLM answers
already cached for the training videos, without per-second supervision?

## 0. Proposal (written before any run; reviewed under rule 4, `REVIEW_RULE4.md`)

**What stays fixed.** Tree, revision-7 checkpoints (`runs/20261110_prior_weight/search_first_level`), cached
`soft_both` answers, prior network, answer table, exact tree posterior (`ctree.marginals`), fitted prior weights, the
wave plan of `cpolicy.run_batch(plan="wave")`, budget K. No VLM call, no GPU, no retraining of the prior network.
Only the per-candidate score that decides which node is asked next changes (`order=` callable).

**Mechanism hypothesis.** HALT's score is the expected entropy reduction under the answer model. The adaptive-policy
study measured that in hateful videos this expectation has rank correlation about 0 with what the real answer does to
the localisation, because real answers deviate from the model (a clean node of a hateful video answers between the
two modelled states; half of the answer variance is shared by the video). A scorer fitted to what real cached answers
did on training videos can absorb these deviations as far as they are predictable from the state (posterior, node
geometry, answers of asked ancestors / siblings / descendants, the mean level of the video's answers so far). It can
only help if (i) there is a label-free quantity, computable on training videos, whose ranking of candidates agrees with
the realised localisation gain, and (ii) the expectation of that quantity given the state is predictable beyond HALT's
score.

**Source.** Learned acquisition functions / learning-to-search for active learning and active feature acquisition
(regress the realised reduction of a loss after an acquisition on simulated acquisition histories: Konyushkova et al.,
"Learning Active Learning from Data", NeurIPS 2017; non-myopic learned acquisition by imitation of a look-ahead expert
with dataset aggregation, Ross et al. 2011 / Liu et al. 2018 "Learning how to actively learn"). Not from hateful-video
detection or localisation.

**Steps.**
1. Upper bounds on test (diagnostic): greedy with the wave plan on (a) the realised per-second label log-likelihood
   (reads labels and unasked answers), (b) each label-free target below evaluated with the real cached answer (reads
   unasked answers, not labels). K = 4 / 8 / 16 against HALT, Uniform + Tree, One-shot on the same checkpoints. (a)
   bounds any selection rule; (b) bounds a scorer that predicted its target perfectly.
2. Label-free targets for "value of asking node n in state h" (h = answers read so far), all computed with the
   unchanged posterior, p = posterior before, p' = posterior after adding n's cached answer:
   - `ref_kish`: gain in expected log-likelihood of a reference posterior q, sum over seconds of
     q log(p'/p) + (1 - q) log((1 - p')/(1 - p)); q = the posterior from ALL cached answers of the video with the
     dependence discount `kish:0.5` (m1);
   - `ref_fine`: the same with q from the answers of the finest disjoint cover only (deepest tree depth whose nodes
     are all queryable);
   - `ref_rank`: gain in Spearman correlation over the seconds between the posterior and the `ref_kish` reference;
   - `held_all` / `held_fine`: gain in the predictive log-probability of the cached answers of the nodes not yet
     asked (mean over all unasked nodes / sum over unasked nodes of the finest cover);
   - `vid`: gain in the log-likelihood of the video-level label under P(G = 1 | answers); `held_vid` = `held_fine` +
     `vid`.
   Agreement with the realised gain (per-second label log-likelihood gain and within-video AUC gain) is measured on
   validation videos along HALT's and a random trajectory: rank correlation within (video, step) and the realised
   gain of the target's best candidate. A target is kept only if clearly above HALT's score.
3. Scorer: gradient-boosted regression trees (sklearn `HistGradientBoostingRegressor`) and a ridge regression, on
   about 50 state / candidate features, target = kept label-free target (per second, and standardised within the
   candidate set). Training rows: training videos, trajectories of HALT, of a random policy (wave plan) and, in a
   second round, of the scorer itself (dataset aggregation). One scorer per checkpoint, the same recipe, features and
   hyperparameters on every corpus. Video-level labels of training videos enter only through `vid`. Validation
   per-second labels select the variant (target, normalisation, model class, round) by validation metrics at K = 8
   summed over the three corpora; they never enter a fit.
4. Evaluation as in `../adaptive_policy`: O and V trials at K = 4 / 8 / 16 / 32; all 60 trials with the own-selection
   protocol and paired bootstrap only if the screen is promising. Acceptance: at K = 8 on all three corpora at least
   +1.0 over both Uniform + Tree and One-shot on AP, ROC and W-AUC, not below them at K = 4 / 16, not more than 0.3
   below HALT on AP / ROC.

**Known risks, stated before the run.** The prior network was trained on the training videos, so their priors are
sharper than on test (distribution shift of the scorer's inputs). The full-tree posterior is not reliable (W2), which
is why the references use the discount or a disjoint cover; their own test quality bounds what `ref_*` can reach. The
scorer cannot foresee an answer: it can reach the expectation of the target given the state, not the answer-reading
bounds of step 1.

**Cost.** CPU only. One exact inference per candidate per step when rows are generated (about 2-6 minutes per
checkpoint and split for 8 calls on the test split in the earlier probe); nothing at test time besides the scorer's
prediction per candidate.
