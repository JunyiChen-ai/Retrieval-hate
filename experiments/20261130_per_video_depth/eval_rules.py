"""Rules that choose the first level per video from its length T alone, evaluated on the stage-A trajectories
(README sections 3 and 4; nothing is replayed: video i takes the scores of the trajectory of its own depth).

Rule families (d = first level of video v; a video whose level d is not fully queryable falls back as in revision 7):
  fixed<d>        the same d for every video;
  validated       revision 7: the d chosen per corpus and budget on the validation labels (stored by the search);
  round<l>        d = round(log2(T / l)): the level whose windows are closest to l seconds (log scale);
  floor<l>        d = floor(log2(T / l)): the deepest level whose windows are at least l seconds long;
  cover<l>        d = max(floor(log2 B), ceil(log2(T / l))): the complete level the budget affords, or a deeper one
                  when its windows would be longer than l seconds;
  rule            README section 4 (qtl.vpolicy.first_level): first level 0 when the greedy first question is a leaf
                  of the question tree (shorter than 8 s) below D = floor(log2 B), else D;
  rule_d5         variant: first level 0 when the greedy first question has depth >= 5 and > D, else D;
  rule_min<l>     variant: the rule, with the sweep level capped at the deepest level whose windows are all at
                  least l seconds long (README section 6);
  rule_leaf<l>    variant: first level 0 whenever the greedy first question is shorter than 8 s, else the sweep
                  level capped as in rule_min<l>;
  rule_thr<l>     sensitivity: the rule with "shorter than l seconds" in place of "shorter than 8 s";
  rule_rev        control: the rule's two modes exchanged (tree mode where the rule sweeps and the reverse);
  rule_rand       control: tree mode for a random set of videos of the same size as the rule's (generator seeded
                  with the trial number and the budget);
  rule_major      control: every video of a checkpoint takes the mode the rule gives to most of its test videos;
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
          ["floor%d" % x for x in (4, 6, 8, 10, 12, 16)] + ["cover%d" % x for x in (12, 16, 20, 24, 32)] + \
          ["rule", "rule_d5", "rule_min8", "rule_min16", "rule_leaf8", "rule_thr7", "rule_thr9", "rule_thr12",
           "rule_thr16", "rule_rev", "rule_rand", "rule_major"]


def depth_of(rule, T, B, trial):
    if rule == "validated":
        return np.full(len(T), trial.validated(B)) if B >= 1 else np.zeros(len(T), dtype=np.int64)
    if rule.startswith("fixed"):
        return np.full(len(T), int(rule[5:]))
    if rule.startswith("rule"):
        D = int(np.floor(np.log2(B))) if B >= 1 else 0
        if rule == "rule":
            return tl.rule_levels(trial, "test", B)
        L, dep = tl.first_question(trial, "test")
        if rule == "rule_d5":
            return np.where((dep >= 5) & (dep > D), 0, D)
        if rule.startswith("rule_min"):
            lev = tl.rule_levels(trial, "test", B)
            return np.where(lev > 0, tl.sweep_cap(T, B, float(rule[8:])), 0)
        if rule.startswith("rule_leaf"):
            return np.where((L >= 0) & (L < 8), 0, tl.sweep_cap(T, B, float(rule[9:])))
        if rule.startswith("rule_thr"):
            return np.where((L >= 0) & (L < float(rule[8:])) & (dep > D), 0, D)
        lev = tl.rule_levels(trial, "test", B)
        if rule == "rule_rev":
            return np.where(lev == 0, D, 0)
        if rule == "rule_rand":
            rng = np.random.default_rng(1000 * trial.k + B)
            out = np.full(len(T), D)
            out[rng.permutation(len(T))[:int((lev == 0).sum())]] = 0
            return out
        if rule == "rule_major":
            return np.full(len(T), 0 if (lev == 0).mean() > 0.5 else D)
        raise ValueError(rule)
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
                    "per trial" if rule == "validated" else " ".join("%.2f" % x for x in share) +
                    (" (first trial)" if rule.startswith("rule") else "")))
        (out_dir / f"rules_{corpus}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
