"""Rules that choose the first level per video from its length T alone, evaluated on the stage-A trajectories
(README sections 3 and 4; nothing is replayed: video i takes the scores of the trajectory of its own depth).

Rule families (d = first level of video v; a video whose level d is not fully queryable falls back as in revision 7):
  fixed<d>        the same d for every video;
  validated       revision 7: the d chosen per corpus and budget on the validation labels (stored by the search);
  round<l>        d = round(log2(T / l)): the level whose windows are closest to l seconds (log scale);
  floor<l>        d = floor(log2(T / l)): the deepest level whose windows are at least l seconds long;
  cover<l>        d = max(floor(log2 B), ceil(log2(T / l))): the complete level the budget affords, or a deeper one
                  when its windows would be longer than l seconds;
every d is clipped to 0..5 (the dumped trajectories). With fewer than 2^d calls the B windows of level d with the
largest EIG (sequentially) are asked; with more, the greedy EIG policy continues after the level.
Readings S / O / A as in README section 1. Output runs/20261130_per_video_depth/rules/rules_<corpus>.json.
    python experiments/20261130_per_video_depth/eval_rules.py [--corpora ...] [--budgets 8] [--rules ...]
"""
import argparse
import json

import numpy as np

import trajlib as tl
from trajlib import g3

DEFAULT = ["fixed0", "fixed1", "fixed2", "fixed3", "fixed4", "fixed5", "validated"] + \
          ["round%d" % x for x in (6, 8, 10, 11, 12, 13, 14, 16, 18, 20, 24)] + \
          ["floor%d" % x for x in (4, 6, 8, 10, 12, 16)] + ["cover%d" % x for x in (12, 16, 20, 24, 32)]


def depth_of(rule, T, B, trial):
    if rule == "validated":
        return np.full(len(T), trial.validated(B)) if B >= 1 else np.zeros(len(T), dtype=np.int64)
    if rule.startswith("fixed"):
        return np.full(len(T), int(rule[5:]))
    x = float(rule[5:])
    lg = np.log2(np.maximum(T, 1) / x)
    if rule.startswith("round"):
        d = np.round(lg)
    elif rule.startswith("floor"):
        d = np.floor(lg)
    elif rule.startswith("cover"):
        d = np.maximum(np.floor(np.log2(max(B, 1))), np.ceil(lg))
    else:
        raise ValueError(rule)
    return np.clip(d, 0, 5).astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpora", nargs="+", default=list(tl.CORPORA))
    ap.add_argument("--budgets", nargs="+", type=int, default=[8])
    ap.add_argument("--rules", nargs="+", default=DEFAULT)
    a = ap.parse_args()
    out_dir = tl.ROOT / "runs/20261130_per_video_depth/rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    for corpus in a.corpora:
        trials = tl.load(corpus)
        if not trials:
            print("==", corpus, "no trajectory files")
            continue
        ref_obj = {k: float(t.stored(8)[0] + t.stored(8)[1]) for k, t in trials.items()}
        T0 = next(iter(trials.values())).split("test")["T"]
        res = {"n_trials": len(trials), "budgets": {}}
        for B in a.budgets:
            print("== %s  %d trials, %d calls: S (revision-7 test-selected trials) | O (own best trial per seed) | "
                  "A (all trials) | mean calls | share of videos at d = 0..5" % (corpus, len(trials), B))
            res["budgets"][str(B)] = {}
            for rule in a.rules:
                if rule == "validated" and B < 1:
                    continue
                val, calls = {}, []
                for k, t in trials.items():
                    T = t.split("test")["T"]
                    ch = depth_of(rule, T, B, t)
                    val[k] = t.mix("test", ch, B)
                    calls.append(float(t.calls("test", ch, B).mean()))
                R = tl.readings(trials, val, ref_obj)
                ch0 = depth_of(rule, T0, B, next(iter(trials.values())))
                share = [float((ch0 == d).mean()) for d in range(6)]
                res["budgets"][str(B)][rule] = {
                    "S": R["S"].tolist(), "S_std": R["S_std"].tolist(), "S_trials": R["S_trials"],
                    "O": R["O"].tolist(), "O_std": R["O_std"].tolist(), "O_trials": R["O_trials"],
                    "A": R["A"].tolist(), "mean_calls": float(np.mean(calls)),
                    "share_first_trial": share if rule != "validated" else None}
                print("  %-10s S %s | O %s | A %s | %.2f | %s" % (
                    rule, g3(R["S"]), g3(R["O"]), g3(R["A"]), np.mean(calls),
                    "per trial" if rule == "validated" else " ".join("%.2f" % x for x in share)))
        (out_dir / f"rules_{corpus}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
