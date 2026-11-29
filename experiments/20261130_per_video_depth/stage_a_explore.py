"""Stage A error analysis (README sections 2 and 3; reads test predictions and test labels, rule 10): on the stored
trajectories of the revision-7 checkpoints, where is the single level (first level 3 at 8 calls) better than the
greedy tree (first level 0), and which label-free per-video quantity separates the two groups of videos?

Prints, per corpus at B calls (default 8):
  1. the fixed-depth rows and the revision-7 row (validated d) in the three readings, and the largest difference
     to the search's stored numbers;
  2. which node lengths the greedy tree asks (share of calls per tree depth and median node length);
  3. per bin of the video length T: metrics of the videos of the bin under first level 0 and D = floor(log2 B)
     (pooled over the bin's seconds; within over the bin's hateful videos), mean over the trials;
  4. the rule "first level D when T <= tau, else 0" (and its reverse) for a grid of tau.
    python experiments/20261130_per_video_depth/stage_a_explore.py [--corpora hatemm hateclipseg dehate] [--budget 8]
"""
import argparse

import numpy as np

import trajlib as tl
from trajlib import f3, g3

BINS = (0, 32, 64, 96, 128, 180, 256, 10 ** 6)
TAUS = (0, 32, 48, 64, 96, 128, 150, 180, 200, 256, 300, 10 ** 6)
PG_BINS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97, 1.01)
THETAS = (0.0, 0.3, 0.5, 0.7, 0.9, 0.97, 1.01)


def subset_metrics(t, sp, d, B, idx):
    S = t.split(sp)
    bi = t.budgets.index(B)
    sd = t.scores(sp, d)[bi]
    sc = {S["vids"][i]: sd[S["off"][i]:S["off"][i + 1]] for i in idx}
    if len({int(x) for v in sc for x in np.unique(S["gt"][v])}) < 2:
        return np.full(3, np.nan)
    m = tl.hc.frame_metrics(sc, S["gt"], S["hate"])
    return np.array([float(m[k]) if m[k] is not None else np.nan for k in tl.METS])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpora", nargs="+", default=list(tl.CORPORA))
    ap.add_argument("--budget", type=int, default=8)
    a = ap.parse_args()
    B = a.budget
    for corpus in a.corpora:
        trials = tl.load(corpus)
        if not trials:
            print("==", corpus, "no trajectory files")
            continue
        D = next(iter(trials.values())).max_depth(B)
        ref_obj = {k: float(t.stored(B)[0] + t.stored(B)[1]) for k, t in trials.items()}
        print("== %s  %d trials, %d calls" % (corpus, len(trials), B))
        fixed = {d: {k: t.mix("test", d, B) for k, t in trials.items()} for d in range(D + 1)}
        worst = max(float(np.abs(fixed[d][k] - t.stored(B, d)).max()) for d in fixed for k, t in trials.items())
        r7 = {k: t.mix("test", t.validated(B), B) for k, t in trials.items()}
        print("  1. largest difference to the search's stored numbers %.6f" % worst)
        for name, val in [("first level %d" % d, fixed[d]) for d in fixed] + [("validated d (revision 7)", r7)]:
            R = tl.readings(trials, val, ref_obj)
            print("     %-26s S %s | O %s (trials %s) | A %s" % (name, g3(R["S"]), g3(R["O"]), R["O_trials"],
                                                                 g3(R["A"])))
        # 2. node lengths asked by the greedy tree
        dep = np.zeros(12)
        lens = []
        for t in trials.values():
            asked = t.arr("test", 0, "asked")[:, :B]
            T = t.split("test")["T"]
            ln = (asked[:, :, 1] - asked[:, :, 0]).astype(float)
            ok = asked[:, :, 0] >= 0
            dd = np.round(np.log2(np.maximum(T[:, None], 1) / np.maximum(ln, 1)))
            for x in dd[ok].astype(int):
                dep[min(x, 11)] += 1
            lens.append(ln[ok])
        lens = np.concatenate(lens)
        print("  2. greedy tree, share of calls per tree depth 0..6+: %s | node length pct 10/50/90: %s" % (
            " ".join("%.2f" % x for x in np.append(dep[:6], dep[6:].sum()) / dep.sum()),
            " ".join("%.0f" % x for x in np.percentile(lens, [10, 50, 90]))))
        # 3. per bin of the video length
        t0 = next(iter(trials.values()))
        S0 = t0.split("test")
        T = S0["T"]
        print("  3. per bin of T: n videos (hateful) | first level 0 | first level %d | level minus tree (mean over "
              "trials)" % D)
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            idx = np.where((T >= lo) & (T < hi))[0]
            if len(idx) < 5:
                continue
            m0 = np.array([subset_metrics(t, "test", 0, B, idx) for t in trials.values()])
            m3 = np.array([subset_metrics(t, "test", D, B, idx) for t in trials.values()])
            print("     T in [%3d, %s): %4d (%3d) | %s | %s | %s" % (
                lo, "%3d" % hi if hi < 10 ** 6 else "inf", len(idx), int(S0["label"][idx].sum()),
                g3(np.nanmean(m0, 0)), g3(np.nanmean(m3, 0)), f3(np.nanmean(m3 - m0, 0))))
        # 4. threshold rules on T
        print("  4. first level %d when T <= tau, else 0 (S | O | A | share of videos at the level); then the "
              "reverse rule" % D)
        for rev in (False, True):
            for tau in TAUS:
                val = {}
                for k, t in trials.items():
                    Tt = t.split("test")["T"]
                    ch = np.where((Tt <= tau) != rev, D, 0)
                    val[k] = t.mix("test", ch, B)
                R = tl.readings(trials, val, ref_obj)
                share = float(((T <= tau) != rev).mean())
                print("     %s tau %7s: S %s | O %s | A %s | %.2f" % (
                    "reverse" if rev else "       ", "inf" if tau >= 10 ** 6 else tau, g3(R["S"]), g3(R["O"]),
                    g3(R["A"]), share))
        # 5. the prior's P(G = 1) (0 calls) and the first node the greedy tree asks
        print("  5. per bin of the prior P(G = 1): n videos (hateful) | first level 0 | first level %d | level minus "
              "tree; mean over trials (bins per trial)" % D)
        for lo, hi in zip(PG_BINS[:-1], PG_BINS[1:]):
            m0, m3, n, nh = [], [], [], []
            for t in trials.values():
                pg = t.arr("test", 0, "pG")[:, 0]
                idx = np.where((pg >= lo) & (pg < hi))[0]
                if len(idx) < 5:
                    continue
                m0.append(subset_metrics(t, "test", 0, B, idx))
                m3.append(subset_metrics(t, "test", D, B, idx))
                n.append(len(idx))
                nh.append(int(t.split("test")["label"][idx].sum()))
            if m0:
                m0, m3 = np.array(m0), np.array(m3)
                print("     P(G) in [%.2f, %.2f): %5.0f (%4.0f) in %2d trials | %s | %s | %s" % (
                    lo, hi, np.mean(n), np.mean(nh), len(n), g3(np.nanmean(m0, 0)), g3(np.nanmean(m3, 0)),
                    f3(np.nanmean(m3 - m0, 0))))
        fd = np.zeros(8)
        for t in trials.values():
            a0 = t.arr("test", 0, "asked")[:, 0]
            Tt = t.split("test")["T"]
            ok = a0[:, 0] >= 0
            dd = np.round(np.log2(Tt[ok] / np.maximum(a0[ok, 1] - a0[ok, 0], 1))).astype(int)
            for x in dd:
                fd[min(x, 7)] += 1
        print("     depth of the greedy tree's first question 0..7+: %s" % " ".join("%.2f" % x for x in fd / fd.sum()))
        print("  6. rules on the prior: first level %d when P(G) < theta, else 0; and when the greedy tree's first "
              "question is shallower than depth k (S | O | A | share at the level)" % D)
        rules = [("P(G) < %.2f" % th, lambda t, th=th: t.arr("test", 0, "pG")[:, 0] < th) for th in THETAS]
        rules += [("P(G) >= %.2f" % th, lambda t, th=th: t.arr("test", 0, "pG")[:, 0] >= th) for th in THETAS[1:-1]]

        def first_depth(t):
            a0 = t.arr("test", 0, "asked")[:, 0]
            Tt = t.split("test")["T"]
            return np.where(a0[:, 0] >= 0, np.round(np.log2(Tt / np.maximum(a0[:, 1] - a0[:, 0], 1))), 99)
        rules += [("first question depth < %d" % k, lambda t, k=k: first_depth(t) < k) for k in (1, 2, 3, 4)]
        for name, fn in rules:
            val, share = {}, []
            for k, t in trials.items():
                lev = fn(t)
                val[k] = t.mix("test", np.where(lev, D, 0), B)
                share.append(float(np.mean(lev)))
            R = tl.readings(trials, val, ref_obj)
            print("     %-26s S %s | O %s | A %s | %.2f" % (name, g3(R["S"]), g3(R["O"]), g3(R["A"]),
                                                            np.mean(share)))


if __name__ == "__main__":
    main()
