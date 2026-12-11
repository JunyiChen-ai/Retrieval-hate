"""[E2 part 2] Table of HALT with Qwen3-VL-8B answers from the official-policy replay files
(runs/20261212_halt_revision/e2_halt_qwen3/replay/<corpus>/seed<s>/trial<k>.json, written by
experiments/20261212_halt_revision/m2/replay.py with the unified evaluator). No metric is computed here.

Reading O (experiments/20261130_dynamic_query/README.md): per seed the trial with the highest test
(pooled AP + pooled ROC) / 2 at K = 8; the K = 16 row is the same trial read at K = 16. 3-seed mean and standard
deviation (population, ddof = 0). Also printed: the validation-selected trial (highest validation AP + ROC at K = 8),
the number of trials per seed, and for comparison the same reading of another replay root (--ref, e.g. the
Qwen2.5-VL-7B replay) when given.

    python experiments/20261212_halt_revision/e2_halt_qwen3/summarize.py [--corpus hateclipseg hatemm]
Writes runs/20261212_halt_revision/e2_halt_qwen3/summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/20261212_halt_revision/e2_halt_qwen3"
SEEDS = (234, 2025, 3407)
METS = ("pooled_ap", "pooled_roc", "within_roc")


def read(root, corpus):
    out = {}
    for s in SEEDS:
        files = sorted((root / corpus / f"seed{s}").glob("trial*.json"), key=lambda p: int(p.stem[5:]))
        if not files:
            return None
        trials = [(p, json.loads(p.read_text())) for p in files]
        obj = lambda r, sp: r["budgets"]["8"][sp]["pooled_ap"] + r["budgets"]["8"][sp]["pooled_roc"]
        picks = {"O": max(trials, key=lambda t: obj(t[1], "test")), "val": max(trials, key=lambda t: obj(t[1], "val"))}
        out[s] = {"n_trials": len(trials)}
        for name, (p, r) in picks.items():
            out[s][name] = {"file": str(p.relative_to(ROOT)), "trial": p.stem,
                            **{f"K{K}": {m: r["budgets"][str(K)]["test"][m] for m in METS} |
                               {"mean_calls": r["budgets"][str(K)]["test_mean_calls"]} for K in (8, 16)}}
    return out


def agg(per_seed, pick, K):
    x = np.array([[per_seed[s][pick][f"K{K}"][m] for m in METS] for s in SEEDS])
    return x.mean(0), x.std(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", default=["hateclipseg", "hatemm", "dehate"])
    ap.add_argument("--ref", default=None, help="another replay root with the same layout, read the same way")
    a = ap.parse_args()
    res = {}
    for c in a.corpus:
        for tag, root in (("qwen3", RUN / "replay"), ("ref", ROOT / a.ref if a.ref else None)):
            if root is None:
                continue
            ps = read(root, c)
            if ps is None:
                print(f"{c} {tag}: no replay files")
                continue
            res.setdefault(c, {})[tag] = {"root": str(root.relative_to(ROOT)), "per_seed": ps}
            print(f"\n{c} [{tag}] {root.relative_to(ROOT)} | trials per seed {[ps[s]['n_trials'] for s in SEEDS]}")
            for pick in ("O", "val"):
                for K in (8, 16):
                    m, sd = agg(ps, pick, K)
                    res[c][tag][f"{pick}_K{K}"] = {"mean": dict(zip(METS, m.tolist())), "std": dict(zip(METS, sd.tolist()))}
                    print(f"  {pick:>3} K={K:<2} AP {100 * m[0]:.1f} ± {100 * sd[0]:.1f} | ROC {100 * m[1]:.1f} ± "
                          f"{100 * sd[1]:.1f} | W-AUC {100 * m[2]:.1f} ± {100 * sd[2]:.1f} | trials "
                          f"{[ps[s][pick]['trial'] for s in SEEDS]} | calls "
                          f"{np.mean([ps[s][pick][f'K{K}']['mean_calls'] for s in SEEDS]):.2f}")
    (RUN / "summary.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
