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
  - optionally replaces the window grid by N equal-length windows per video (`--uniform N`, reviewer_additions/README.md
    part A): window i = [i * duration / N, (i + 1) * duration / N), so every video gets exactly N calls whatever its
    length. Frames per call stay the script's rule (the 1 fps frames inside the window, at most MAX_FRAMES at uniform
    positions; a window that contains no 1 fps frame, i.e. a window shorter than 1 s, takes the nearest frame --
    vllm_common.frames_in). Only `naive_prompt.windows` and the stored native rate are replaced; setting name `u<N>`;
  - optionally runs on the validation cohort (`--split val`, reviewer_additions/README.md part D): the snapshot then
    reads the id list and manifest of _val_cohort/ and the Whisper rows of _val_cohort/asr/ (make_val_cohort.py) and
    the outputs go to <setting>/<corpus>_val/, so no test output is touched;
  - writes to runs/20261212_halt_revision/e2_same_vlm_dense/<setting>/<corpus>/ of this repository.
Prompt, frame decoding (1 fps JPEG, longer side 640), uniform frame choice, Whisper large-v3 words of the window,
Yes / No log-odds read-out (bf16 weights, fp32 output layer), window -> 4 fps raster are the snapshot's code.

    python dense.py infer  --arm vlm_qwen25 --dataset HateMM [--window S | --uniform N | --no-text] [--max-frames N] [--split val]   # GPU
    python dense.py raster --arm vlm_qwen25 --dataset HateMM [same flags]                              # CPU
Evaluation: evaluate.py.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(ROOT, "runs", "20261212_halt_revision", "e2_same_vlm_dense")
SNAP = os.path.join(OUT, "_hf_code_16104f5")
SPLIT = "test"
if "--split" in sys.argv:                    # before the snapshot is imported: it reads the cohort directory at import
    _i = sys.argv.index("--split")
    SPLIT = sys.argv[_i + 1]
    del sys.argv[_i:_i + 2]
    if SPLIT not in ("test", "val"):
        raise SystemExit("--split test | val")
VAL = os.path.join(OUT, "_val_cohort")
# read by the snapshot's modules at import: this repository's test (or validation) cohorts and the output root
os.environ["LF_ALT_COHORT_DIR"] = VAL if SPLIT == "val" else os.path.join(SNAP, "data", "rh_hcs_split", "cohort")
os.environ["LF_RUN_ROOT"] = os.path.join(OUT, "_lf")
sys.path.insert(0, SNAP)
sys.path.insert(0, os.path.join(SNAP, "experiments", "20261113_lf_baselines"))
import naive_prompt as NP                                              # noqa: E402

if SPLIT == "val":                           # Whisper rows of the validation videos (same format, make_val_cohort.py)
    NP.L.ASR_DIR = os.path.join(VAL, "asr")
    assert all(NP.L.alt_cohort(d) for d in NP.L.DATASETS), "run make_val_cohort.py first"

NAME = {"vlm_qwen25": "Qwen2.5-VL-7B", "vlm": "Qwen3-VL-8B", "vlm_internvl": "InternVL3.5-8B"}
NP.MODELS["vlm_qwen25"] = "Qwen/Qwen2.5-VL-7B-Instruct"
NP.FRAME_ARMS = tuple(NP.FRAME_ARMS) + ("vlm_qwen25",)
DEFAULT_MAX_FRAMES = NP.MAX_FRAMES
UNIFORM = 0                                  # --uniform N: N equal-length windows per video (0 = the script's grid)


def uniform_windows(duration):
    return [(i * duration / UNIFORM, (i + 1) * duration / UNIFORM) for i in range(UNIFORM)]


def setting_name(arm):
    t = NP.tag() or "w8"
    if UNIFORM:
        t = "_".join(["u%d" % UNIFORM] + [x for x in t.split("_") if x != "wall"])
    if NP.MAX_FRAMES != DEFAULT_MAX_FRAMES:
        t += "_f%d" % NP.MAX_FRAMES
    return "%s_%s" % (NAME[arm], t)


def out_dir(arm, ds):
    return os.path.join(OUT, setting_name(arm), ds.lower() + ("_val" if SPLIT == "val" else ""))


def main():
    argv = sys.argv[1:]
    if "--max-frames" in argv:
        i = argv.index("--max-frames")
        NP.MAX_FRAMES = int(argv[i + 1])
        del argv[i:i + 2]
    if "--uniform" in argv:
        global UNIFORM
        i = argv.index("--uniform")
        UNIFORM = int(argv[i + 1])
        del argv[i:i + 2]
        if UNIFORM < 1 or "--window" in argv:
            raise SystemExit("--uniform N needs N >= 1 and excludes --window")
        argv += ["--window", "0"]            # the script's whole-video branch; its window list is replaced below
        NP.windows = uniform_windows
        NP.SET["uniform"] = UNIFORM          # shown in infer.log's setting line
        row0 = NP.L.row

        def row(method, ds, vid, duration, curve, native_rate, *a, **k):   # stored native rate = windows per second
            if native_rate is not None:
                native_rate = UNIFORM / duration
            return row0(method, ds, vid, duration, curve, native_rate, *a, **k)
        NP.L.row = row
    if "--arm" in argv and argv[argv.index("--arm") + 1] not in NAME:
        raise SystemExit("arms here: %s" % sorted(NAME))
    NP.out_dir = out_dir
    sys.argv = [sys.argv[0]] + argv
    NP.main()


if __name__ == "__main__":
    main()
