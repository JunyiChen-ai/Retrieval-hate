# Rule 4 proposal review: learned question-selection scorer

**Verdict: GO.** Date 2026-12-13. Reviewed: section 0 of `README.md` in this directory (proposal text as written
before any run). Reviewer: independent agent, one pass, read-only.

## 1. Literature search (web search, 2026-12-13)

| # | Query | Finding |
|---|---|---|
| 1 | hateful video detection localization active querying learned acquisition function query selection VLM | LELA (arXiv 2602.09637), MultiHateLoc (2512.10408), HateClipSeg (2508.01712), MARS (2601.15115). None selects queries; none learns an acquisition score. |
| 2 | "hate" video temporal localization "learning to ask" / "question selection" / "information gain" VLM adaptive queries | LELA, TANDEM (2601.11178), MultiHateLoc. No adaptive question selection in any. |
| 3 | hateful video detection active learning / "active feature acquisition" / "learning to search" multimodal hate video | HateMM, MultiHateClip, ImpliHateVid, CLARA (2608.15905), temporal label noise paper, meme-to-video transfer. No active learning, feature acquisition or learning to search. |
| 4 | TANDEM RL action space; LELA multi-stage prompting query selection | TANDEM: reinforcement learning in which a vision-language and an audio-language model are optimised on each other's context for temporal grounding of hate; from abstract/snippets it is model fine-tuning, not a learned rule for which segment to query. Full text not read (action space not confirmed). LELA: fixed multi-stage prompting on every frame, training-free. |
| 5 | video anomaly detection VLM adaptive query selection learned policy which segments to query budget | Adjacent task only: Anom-pi "Learning to Watch" (2607.00622) trains a policy (RL) for where to query / when to stop; QVAD (2604.03040) LLM agent picks follow-up questions, training-free; SAAF (2610.32486) training-free frame selection; VERA (2412.01095) learns guiding questions, no segment selection. |
| 6 | learned acquisition function regress realised gain select frames or segments for video LLM temporal grounding | Adjacent task only: HORNet (2603.18850), ViaRL (2505.15447), VideoITG (2507.13353), FrameOracle (2510.03584): learned frame selectors for video QA, trained with RL or grounding annotations. No regression of realised posterior gain on label-free targets. |

Result: no hateful video detection or localisation paper found that uses a learned acquisition function, learned
query selection, or active querying. The nearest work is in video anomaly detection and video QA (Anom-pi, HORNet,
FrameOracle); these are other tasks, so they do not trigger condition 1. They should be cited as related work, and
the paper claim should not be "first learned query policy for a VLM on video" in general.

Limits of the search: web search snippets only, no full-text reading; TANDEM's action space is the one item not
confirmed from full text. If its policy turns out to select temporal segments to query, re-check condition 1.

## 2. The four STOP conditions

1. Source method already used for hateful video detection/localisation: **no** (section 1).
2. Pure training/test ensemble: **no**. The scorer outputs a ranking of candidate tree nodes. The per-second scores
   still come from the one unchanged exact posterior; no predictions of two models are combined.
3. Pure calibration / post-processing / smoothing: **no**. The change acts before the VLM call (which node is asked),
   not on the output scores. Note: the `ref_kish` reference uses the dependence discount `kish:0.5`; this is used
   only to build a training target, not applied to the reported scores. Keep it that way.
4. Pure engineering trick: **no**. It is a new learned component with its own training target and training data
   (simulated acquisition histories on cached answers), not a hyperparameter, feature or config change.

Objections of the type "the target may not be predictable", "scorer may collapse to HALT's score" are not grounds
for STOP under rule 4 and are left to the test result (step 1 upper bounds and step 4 acceptance).

## 3. Compliance flags (recorded, not blocking)

- **Rule 3.** The scorer is a second learned model, but it produces selection decisions, not predictions that are
  merged with the posterior. Its training targets come from the same single posterior and the same single VLM's
  cached answers, so this is not aggregation of several models into a training target. Record as: compliant on
  current reading; user may want to confirm, because rule 3 wording includes "decision".
- **Rule 13.** Proposal states one recipe, one feature set, one set of hyperparameters on all corpora, one scorer per
  checkpoint. Variant selection (target, normalisation, model class, aggregation round) is by validation metrics
  summed over the three corpora, so one variant is chosen for all. Compliant as long as no per-corpus variant is
  reported.
- **Validation per-second labels.** Used only to measure target/realised-gain agreement and to select the variant;
  no fit uses them. Within the 2026-09-29 ruling. Selection of "which target is kept" in step 2 is also on
  validation, not test: keep it so.
- **Training targets.** `ref_*`, `held_*` are label-free. `vid` / `held_vid` use training video-level labels, which
  are the weak supervision already allowed. No per-second label enters a target.
- **Step 1 upper bounds** read test per-second labels and unasked answers. They are diagnostics only and must not
  be reported as method numbers or used to select the variant.
- **Rule 14(d)/(g).** Acceptance in step 4 is defined before the run. If adopted as part of the method, the
  ablation (learned scorer vs expected-information-gain score) must meet the .01 mean drop on all three corpora
  before it is claimed as a novelty; the scorer's hyperparameters must be declared before fitting.
- **Rule 7 / rule 14(a).** The study reuses revision-7 checkpoints without a new search. Acceptable for a screen;
  a claim needs the 3-seed numbers on the checkpoints of the full searches.
- Scorer inputs on training videos differ from test (prior network was trained on them); the proposal states this.
  It is a result-level question, not a rule 4 matter.
