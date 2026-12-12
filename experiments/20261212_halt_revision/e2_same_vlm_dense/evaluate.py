#!/usr/bin/env python3
"""Evaluate the dense-prompting runs of dense.py on this repository's test cohorts (README.md).

For every <setting>/<corpus>/predictions.jsonl under runs/20261212_halt_revision/e2_same_vlm_dense/ the 4 fps curve is
converted to the 1 fps grid and evaluated exactly as the existing dense rows were: the function `one` of
experiments/20261115_hf_baselines/reeval.py (4 fps -> 1 fps mean, cut / pad to the GT length, hier_evidence_common
write_scores, scripts/reproduction_baselines/eval_baseline_scores.py --require-full-coverage). That file is loaded by
path, not copied, so conversion and evaluator call cannot differ from the rows of tab:vlm_windows.
Writes <setting>/<corpus>/{scores.jsonl, metrics.json, convert.json} and summary.json (metrics, calls per video and
frames per call over the test cohort from units.jsonl, seconds per video from infer.log).

Validation runs (dense.py --split val, directories <setting>/<corpus>_val/; reviewer_additions/README.md part D) go
through the same function `one`; its evaluator call is given --split val instead of test (the argument is replaced in
the command `one` builds, nothing else), ids and per-second GT from the same loaders with split "val". Their entry in
summary.json is <setting> -> "<corpus>_val".
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "20261212_halt_revision" / "e2_same_vlm_dense"
spec = importlib.util.spec_from_file_location("hf_reeval", ROOT / "experiments" / "20261115_hf_baselines" / "reeval.py")
RE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RE)
hc = RE.hc
CORPORA = ["hatemm", "hateclipseg", "dehate"]


def test_cohort(corpus, split="test"):
    """Test (or validation) ids and per-second GT as hier_evidence_common.load_fixed_cohort returns them for the split
    (split ids that have a GT array). load_fixed_cohort itself also checks the train features, which are not on
    uoa-lab2; the evaluator's --require-full-coverage checks the id set independently."""
    from hate_common import data as hdata
    gt = hdata.gt_arrays(corpus, split)
    ids = [v for v in hdata.load_split(corpus, split) if v in gt]
    if set(ids) != set(gt):
        raise SystemExit("%s GT coverage mismatch for %s" % (split, corpus))
    return ids, gt


def run_with_split(split):
    """subprocess.run for reeval.one with the evaluator's --split argument set to `split`."""
    def run(cmd, **kw):
        cmd = list(cmd)
        i = cmd.index("--split")
        assert cmd[i + 1] == "test"
        cmd[i + 1] = split
        return subprocess.run(cmd, **kw)
    return types.SimpleNamespace(run=run, DEVNULL=subprocess.DEVNULL)


def usage(d, ids):
    """calls per video, frames per call, seconds per video for the test-cohort videos of one run directory."""
    ids = set(ids)
    n_calls, frames = 0, []
    nv = 0
    for line in open(d / "units.jsonl"):
        r = json.loads(line)
        if r["video_id"] not in ids:
            continue
        nv += 1
        n_calls += len(r["units"])
        frames += [u["n_frames"] for u in r["units"]]
    secs, vids = 0, 0
    for line in open(d / "infer.log"):
        m = re.search(r"chunk \d+/\d+: (\d+) videos, .* (\d+) s$", line.strip())
        if m:
            vids += int(m.group(1))
            secs += int(m.group(2))
    return {"n_videos": nv, "calls_per_video": n_calls / nv, "frames_per_call_mean": sum(frames) / len(frames),
            "frames_per_call_min": min(frames), "frames_per_call_max": max(frames),
            "seconds_per_video": secs / vids if vids else None, "timed_videos": vids, "timed_seconds": secs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--settings", nargs="*", help="default: every directory with a predictions.jsonl")
    a = ap.parse_args()
    summ_path = OUT / "summary.json"
    summ = json.load(open(summ_path)) if summ_path.exists() else {}
    cohort = {}
    for sdir in sorted(p for p in OUT.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if a.settings and sdir.name not in a.settings:
            continue
        for corpus, split in [(c, sp) for sp in ("test", "val") for c in CORPORA]:
            key = corpus if split == "test" else corpus + "_val"
            d = sdir / key
            if not (d / "predictions.jsonl").exists():
                continue
            if (corpus, split) not in cohort:
                cohort[(corpus, split)] = test_cohort(corpus, split)
            tid, tgt = cohort[(corpus, split)]
            if split == "test":
                res = RE.one(sdir.name, d, corpus, ".", tid, tgt, OUT)
            else:                                # same function; evaluator --split val; outputs in <corpus>_val/
                made = not (sdir / corpus).exists()
                RE.subprocess = run_with_split("val")
                try:
                    res = RE.one(sdir.name, d, corpus, "../" + key, tid, tgt, OUT)
                finally:
                    RE.subprocess = subprocess
                if made and (sdir / corpus).is_dir() and not any((sdir / corpus).iterdir()):
                    (sdir / corpus).rmdir()      # empty parent that the "../" output path created
                res["split"] = "val"
            res.update(usage(d, tid))
            summ.setdefault(sdir.name, {})[key] = res
            print("%-24s %-15s AP %.4f ROC %.4f within %.4f calls %.1f frames %.2f s/video %s" % (
                sdir.name, key, res["ap"], res["roc"], res["within"], res["calls_per_video"],
                res["frames_per_call_mean"], res["seconds_per_video"]), flush=True)
            summ_path.write_text(json.dumps(summ, indent=1) + "\n")


if __name__ == "__main__":
    main()
