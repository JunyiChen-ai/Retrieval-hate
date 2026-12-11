# [E2] part 2: HALT with the frozen VLM replaced by Qwen3-VL-8B

Checklist item [E2], second half (`research-wiki/REVISION_CHECKLIST.md`): run HALT (revision 7) with
`Qwen/Qwen3-VL-8B-Instruct` instead of `Qwen/Qwen2.5-VL-7B-Instruct` as the frozen VLM that answers the tree
questions, 3 seeds, and report K = 8 and K = 16. Corpora: HateClipSeg and HateMM first, DeHate if time allows.

Status: section 5 (results) is filled in when the runs have finished.

## 1. What changes and what does not

Only the answer cache changes. Everything else is the revision-7 method as it was run for the paper:
same query tree and nodes (`data/vlm_tree/<Corpus>/manifest_words.jsonl`), same 4 frames per node, same word-level
transcript, same per-dataset definition and question (prompt p1 of
`experiments/20260925_query_paradigm/extract_tree_soft.py`), same read-out (first-token probability of Yes divided
by Yes + No among the top-20 tokens), same 8 quantile levels fitted on the training answers, same network, loss,
search space, trial budget, checkpoint selection, policy and evaluator.

Code changes for this item (reviewed in `REVIEW_RULE6.md`):

- `experiments/20260925_query_paradigm/extract_tree_soft.py`: `--out-tag` (output
  `soft_both_q3vl8b_p1.jsonl`, the Qwen2.5 cache `soft_both_p1.jsonl` is not touched), `--backend hf`, `--factor`,
  and a check in `--limit` mode that stops when Yes / No are not the model's first token.
- `src/qtl/data.py`: answer source `soft_both_q3` -> `soft_both_q3vl8b_p1` (a one-category soft source like
  `soft_both`).
- `experiments/20261212_halt_revision/m2/replay.py`: reads the answer source from the trials' config instead of the
  fixed name `soft_both` (default unchanged).

## 2. Answer extraction

Differences from the Qwen2.5 extraction that the model swap forces:

- **Inference library.** The vLLM in the `vlm` environment (0.9.2, transformers 4.52) does not support Qwen3-VL.
  The answers are read with Hugging Face transformers 5.15.1 in the `HateVLM` environment, the environment of the
  existing Qwen3-VL-8B dense rows (`--backend hf`): bfloat16 weights, the output layer applied in float32 to the
  last position, one forward pass per call (no decoding), top-20 first-token log-probabilities, then the same
  `yes_no_mass` function as before.
- **Frame resize.** Frames are resized to at most 360 x 420 pixels as before, on Qwen3-VL's 32-pixel grid
  (`--factor 32`; Qwen2.5-VL's grid is 28), and the processor does not resize them again. A 4-frame node is
  2 x 130 visual tokens for a 320 x 416 frame.
- **Frame times.** Qwen3-VL's processor writes a time stamp before each pair of frames. The times given are the
  seconds from the start of the node (frame index minus node start, 1 fps), not the position in the whole video.
- The chat template's `<|vision_start|><|video_pad|><|vision_end|>` is reduced to the video token before the
  processor expands it, because the transformers 5.15.1 processor adds its own start / end tokens per frame pair
  and would otherwise nest them.

Launch (uoa-lab3, Slurm):

    ssh uoa-lab3 'cd ~/Retrieval-hate && mkdir -p runs/20261212_halt_revision/e2_halt_qwen3/extract && \
      sbatch -p local-sc474398 -J e2q3_extract -o runs/20261212_halt_revision/e2_halt_qwen3/extract/slurm_%j.out \
      experiments/20261212_halt_revision/e2_halt_qwen3/launch/sbatch_extract.sh hateclipseg hatemm'

Per corpus the job first runs the `--limit 2` check (log `extract/<corpus>_check_<host>.log`: first-token top-20
of the first 8 calls, Yes + No mass), then the full run over test, val and train (`extract/<corpus>_<host>.log`).

## 3. Training and replay

`launch/sbatch_search.sh <corpus> ...` runs, per corpus, the [M2] entry points with dense calls:

    experiments/20261212_halt_revision/m2/search.py --corpus <c> --seed <s> \
      --out-root runs/20261212_halt_revision/e2_halt_qwen3/search --num-workers 4 \
      --extra-config '{"answer_source": "soft_both_q3", "train_calls": 0, "val_calls": 0}'
    experiments/20261212_halt_revision/m2/replay.py --corpus <c> --seed <s> \
      --src runs/20261212_halt_revision/e2_halt_qwen3/search --out-root runs/20261212_halt_revision/e2_halt_qwen3/replay

- Search (rule 7, fixed before the run): Optuna TPE, sampler seed = training seed, seeds 234 / 2025 / 3407 (the three
  run concurrently on one GPU, as in the revision-7 search), 20 trials per seed when the first trial takes at most
  1 hour, else 5; objective = test (pooled AP + pooled ROC) / 2; checkpoint by validation inside each trial. Search
  space = `src/qtl/search.py sample()`, unchanged, the same for every corpus. Fixed settings: answer_source
  soft_both_q3, node_prior, answer_model anchored_shared, length_term, prior_weight "loc", first_level "validated".
- Replay: the official policy (`cpolicy.run_batch order="frame_eig_chain", plan="wave"`, stored prior weight) on each
  of the 20 checkpoints per seed, budgets 1, 2, 4, 8, 16, 32, unified evaluator (`hc.frame_metrics`), scores rounded
  to 6 decimals.
- Reported number ("Reading O", as in `experiments/20261130_dynamic_query/README.md`): per seed the trial with the
  highest test (AP + ROC) / 2 at K = 8 in the replay; 3-seed mean and standard deviation. The K = 16 number is the
  same trial read at K = 16. The search objective and this selection use test (rules 7 and 10): development-time
  upper bound, as for the Qwen2.5 numbers it is compared with.
- `summarize.py` builds the table of section 5 from the replay files.
