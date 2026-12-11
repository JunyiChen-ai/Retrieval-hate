#!/usr/bin/env python3
"""Fixed-window dense prompting with the inference script of the existing dense rows of tab:vlm_windows
(README.md in this directory).

The Qwen3-VL-8B / InternVL3.5-8B rows were produced by `experiments/20261113_lf_baselines/naive_prompt.py` of the
Hate-follow-up project at its commit "naive_prompt.py: --window / --no-text / --question settings ..." (16104f5,
2026-11-16). This wrapper runs that file unchanged from a snapshot of that commit
(runs/20261212_halt_revision/e2_same_vlm_dense/_hf_code_16104f5/, exported with `git archive`) and only
  - registers one more frame arm, `vlm_qwen25` = Qwen/Qwen2.5-VL-7B-Instruct (HALT's VLM), read through the same
    `src/mllm_judge.py Judge` (family qwen2_5_vl is already in its table);
  - optionally replaces the cap of frames per call (`--max-frames N`, default = the script's own 8);
  - writes to runs/20261212_halt_revision/e2_same_vlm_dense/<setting>/<corpus>/ of this repository.
Prompt, frame decoding (1 fps JPEG, longer side 640), uniform frame choice, Whisper large-v3 words of the window,
Yes / No log-odds read-out (bf16 weights, fp32 output layer), window -> 4 fps raster are the snapshot's code.

    python dense.py infer  --arm vlm_qwen25 --dataset HateMM [--window S | --no-text] [--max-frames N]   # GPU
    python dense.py raster --arm vlm_qwen25 --dataset HateMM [same flags]                              # CPU
Evaluation: evaluate.py.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(ROOT, "runs", "20261212_halt_revision", "e2_same_vlm_dense")
SNAP = os.path.join(OUT, "_hf_code_16104f5")
# read by the snapshot's modules at import: this repository's test cohorts and the output root
os.environ["LF_ALT_COHORT_DIR"] = os.path.join(SNAP, "data", "rh_hcs_split", "cohort")
os.environ["LF_RUN_ROOT"] = os.path.join(OUT, "_lf")
sys.path.insert(0, SNAP)
sys.path.insert(0, os.path.join(SNAP, "experiments", "20261113_lf_baselines"))
import naive_prompt as NP                                              # noqa: E402

NAME = {"vlm_qwen25": "Qwen2.5-VL-7B", "vlm": "Qwen3-VL-8B"}
NP.MODELS["vlm_qwen25"] = "Qwen/Qwen2.5-VL-7B-Instruct"
NP.FRAME_ARMS = tuple(NP.FRAME_ARMS) + ("vlm_qwen25",)
DEFAULT_MAX_FRAMES = NP.MAX_FRAMES


def setting_name(arm):
    t = NP.tag() or "w8"
    if NP.MAX_FRAMES != DEFAULT_MAX_FRAMES:
        t += "_f%d" % NP.MAX_FRAMES
    return "%s_%s" % (NAME[arm], t)


def out_dir(arm, ds):
    return os.path.join(OUT, setting_name(arm), ds.lower())


def main():
    argv = sys.argv[1:]
    if "--max-frames" in argv:
        i = argv.index("--max-frames")
        NP.MAX_FRAMES = int(argv[i + 1])
        del argv[i:i + 2]
    if "--arm" in argv and argv[argv.index("--arm") + 1] not in NAME:
        raise SystemExit("arms here: %s" % sorted(NAME))
    NP.out_dir = out_dir
    sys.argv = [sys.argv[0]] + argv
    NP.main()


if __name__ == "__main__":
    main()
