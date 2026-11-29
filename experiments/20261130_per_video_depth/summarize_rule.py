"""Tables of README sections 5-7: the per-video rule (qtl.vpolicy, README section 4) against fixed first levels and
revision 7 on the revision-7 checkpoints.

Rows: fixed 0 (greedy tree), fixed D = floor(log2 B) (the complete level first), validated d (revision 7, as stored by
the search), the rule. The rule's numbers come from the stored fixed-depth trajectories (each video takes the
trajectory of its own first level, trajlib.Trial.mix); when the replay of the rule's own code path is present
(replay_rule.py, runs/20261130_per_video_depth/rule/), its numbers are compared and the largest difference printed.
Readings S / O / A as in README section 1. Also: per-seed numbers at 8 calls, the three-corpus means, 1-32 calls, and
which videos are in tree mode (share by corpus, label, length, prior P(G)).
    python experiments/20261130_per_video_depth/summarize_rule.py [--corpora hatemm hateclipseg dehate]
Output runs/20261130_per_video_depth/summary_<corpus>.json and summary_all.json. Nothing is replayed here.
"""
import argparse
import json

import numpy as np

import trajlib as tl
from trajlib import f3, g3

BUDGETS = (1, 2, 4, 8, 16, 32)
RULE_DIR = tl.ROOT / "runs/20261130_per_video_depth/rule"
OUT = tl.ROOT / "runs/20261130_per_video_depth"
T_BINS = (0, 32, 64, 128, 256, 10 ** 6)
PG_BINS = (0.0, 0.1, 0.5, 0.9, 1.01)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpora", nargs="+", default=list(tl.CORPORA))
    a = ap.parse_args()
    allres = {}
    for corpus in a.corpora:
        trials = tl.load(corpus)
        if len(trials) < 60:
            print("==", corpus, "skipped: %d trajectory files" % len(trials))
            continue
        ref_obj = {k: float(t.stored(8)[0] + t.stored(8)[1]) for k, t in trials.items()}
        res = {"n_trials": len(trials), "budgets": {}}
        print("== %s (%d trials)" % (corpus, len(trials)))
        worst_replay, n_replay = 0.0, 0
        for B in BUDGETS:
            D = int(np.floor(np.log2(B)))
            rows = {"fixed0": lambda t: np.zeros(len(t.split("test")["T"]), dtype=np.int64),
                    "fixedD": lambda t: np.full(len(t.split("test")["T"]), D),
                    "validated": lambda t: np.full(len(t.split("test")["T"]), t.validated(B)),
                    "rule": lambda t: tl.rule_levels(t, "test", B)}
            res["budgets"][str(B)] = {}
            print("  %2d calls: S | O | A | share of videos at first level 0 | mean calls" % B)
            for name, fn in rows.items():
                val, share, calls = {}, [], []
                for k, t in trials.items():
                    ch = fn(t)
                    val[k] = t.mix("test", ch, B)
                    share.append(float((ch == 0).mean()))
                    calls.append(float(t.calls("test", ch, B).mean()))
                    rp = RULE_DIR / corpus / k[0] / f"trial{k[1]}.json"
                    if name == "rule" and rp.exists():
                        r = json.loads(rp.read_text())["budgets"][str(B)]
                        worst_replay = max(worst_replay, float(np.abs(
                            np.array([r["test"][m] for m in tl.METS]) - val[k]).max()),
                            abs(r["test_mean_calls"] - calls[-1]))
                        n_replay += 1
                R = tl.readings(trials, val, ref_obj)
                res["budgets"][str(B)][name] = {
                    "S": R["S"].tolist(), "S_std": R["S_std"].tolist(), "S_trials": R["S_trials"],
                    "S_per_seed": {s: val[(s, R["S_trials"][i])].tolist() for i, s in enumerate(R["seeds"])},
                    "O": R["O"].tolist(), "O_std": R["O_std"].tolist(), "O_trials": R["O_trials"],
                    "O_per_seed": {s: val[(s, R["O_trials"][i])].tolist() for i, s in enumerate(R["seeds"])},
                    "seeds_of_trials": R["seeds"],
                    "A": R["A"].tolist(), "first_level_0_share": float(np.mean(share)),
                    "mean_calls": float(np.mean(calls))}
                print("    %-10s S %s (std %s) | O %s (std %s; trials %s of %s) | A %s | %.3f | %.2f" % (
                    name, g3(R["S"]), g3(R["S_std"]), g3(R["O"]), g3(R["O_std"]), R["O_trials"],
                    [s[4:] for s in R["seeds"]], g3(R["A"]), np.mean(share), np.mean(calls)))
            b = res["budgets"][str(B)]
            for other in ("validated", "fixed0", "fixedD"):
                print("    rule minus %-10s S %s | O %s | A %s" % (other, *[
                    f3(np.array(b["rule"][r]) - np.array(b[other][r])) for r in ("S", "O", "A")]))
            if B == 8:
                for name in rows:
                    print("    per seed (234 / 2025 / 3407) %-10s S %s | O %s" % (
                        name, "; ".join(g3(b[name]["S_per_seed"][s]) for s in tl.SEEDS),
                        "; ".join(g3(b[name]["O_per_seed"][s]) for s in tl.SEEDS)))
        res["replay_check"] = {"n_compared": n_replay, "max_abs_diff": worst_replay}
        print("  replay of the rule's own code path against the stored trajectories: %d (trial, budget) pairs, "
              "largest difference %.6f" % (n_replay, worst_replay))
        # which videos are in tree mode at 8 calls
        rowsd = []
        for t in trials.values():
            S = t.split("test")
            lev = tl.rule_levels(t, "test", 8)
            a0 = t.arr("test", 0, "asked")[:, 0]
            ln = np.where(a0[:, 0] >= 0, a0[:, 1] - a0[:, 0], -1)
            pg = t.arr("test", 0, "pG")[:, 0]
            rowsd.append(np.stack([lev == 0, S["label"], S["T"], pg, ln], 1))
        rowsd = np.concatenate(rowsd).astype(float)
        tree = rowsd[:, 0] == 1
        diag = {"tree_mode_share": float(tree.mean()),
                "tree_mode_share_hateful": float(tree[rowsd[:, 1] == 1].mean()),
                "tree_mode_share_other": float(tree[rowsd[:, 1] == 0].mean()),
                "by_T": {}, "by_PG": {},
                "T_median": {"tree": float(np.median(rowsd[tree, 2])) if tree.any() else None,
                             "sweep": float(np.median(rowsd[~tree, 2]))},
                "PG_median": {"tree": float(np.median(rowsd[tree, 3])) if tree.any() else None,
                              "sweep": float(np.median(rowsd[~tree, 3]))},
                "hateful_share": {"tree": float(rowsd[tree, 1].mean()) if tree.any() else None,
                                  "sweep": float(rowsd[~tree, 1].mean())},
                "first_question_length_pct_10_50_90": [float(x) for x in np.percentile(
                    rowsd[rowsd[:, 4] > 0, 4], [10, 50, 90])]}
        for lo, hi in zip(T_BINS[:-1], T_BINS[1:]):
            m = (rowsd[:, 2] >= lo) & (rowsd[:, 2] < hi)
            if m.any():
                diag["by_T"]["%d-%s" % (lo, hi if hi < 10 ** 6 else "inf")] = [float(m.mean()), float(tree[m].mean())]
        for lo, hi in zip(PG_BINS[:-1], PG_BINS[1:]):
            m = (rowsd[:, 3] >= lo) & (rowsd[:, 3] < hi)
            if m.any():
                diag["by_PG"]["%.1f-%.1f" % (lo, min(hi, 1.0))] = [float(m.mean()), float(tree[m].mean())]
        res["tree_mode_8_calls"] = diag
        print("  tree mode at 8 calls: share %.3f (hateful videos %.3f, others %.3f) | median T tree / sweep %s / "
              "%.0f | median P(G) %s / %.2f | hateful share %s / %.2f" % (
                  diag["tree_mode_share"], diag["tree_mode_share_hateful"], diag["tree_mode_share_other"],
                  diag["T_median"]["tree"], diag["T_median"]["sweep"],
                  None if diag["PG_median"]["tree"] is None else round(diag["PG_median"]["tree"], 2),
                  diag["PG_median"]["sweep"],
                  None if diag["hateful_share"]["tree"] is None else round(diag["hateful_share"]["tree"], 2),
                  diag["hateful_share"]["sweep"]))
        print("    by T (share of videos, tree-mode share): %s" % "; ".join(
            "%s %.2f, %.2f" % (k, *v) for k, v in diag["by_T"].items()))
        print("    by prior P(G) (share of videos, tree-mode share): %s" % "; ".join(
            "%s %.2f, %.2f" % (k, *v) for k, v in diag["by_PG"].items()))
        (OUT / f"summary_{corpus}.json").write_text(json.dumps(res, indent=1) + "\n")
        allres[corpus] = res
    if len(allres) == 3:
        print("== three-corpus means, 8 calls (AP / ROC / within): S | O | A")
        means = {}
        for name in ("fixed0", "fixedD", "validated", "rule"):
            means[name] = {r: np.mean([allres[c]["budgets"]["8"][name][r] for c in tl.CORPORA], 0).tolist()
                           for r in ("S", "O", "A")}
            print("  %-10s %s | %s | %s" % (name, g3(means[name]["S"]), g3(means[name]["O"]), g3(means[name]["A"])))
        (OUT / "summary_all.json").write_text(json.dumps({"three_corpus_means_8_calls": means}, indent=1) + "\n")


if __name__ == "__main__":
    main()
