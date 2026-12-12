"""Agreement of the label-free targets with the realised localisation gain (README step 2), from the rows recorded
by lv_run.py (rec_halt, rec_random) on a split with per-second labels. Diagnosis: reads per-second labels.

    python experiments/20261212_halt_revision/learned_value/lv_agree.py [--split val] [--sets O V] [--steps 8]

Per candidate set (one video at one step, at least 3 candidates): Spearman correlation between a score (each
label-free target computed with the candidate's cached answer; HALT's expected-information score; and, when scorers
are given with --variants, the scorer's prediction) and the realised gain (dll = per-second label log-likelihood,
dauc = within-video AUC); and the realised gain of the score's best candidate next to the mean and the best over the
candidates. Means over candidate sets, then over checkpoints. Output: <OUT>/agree_<split>.json / .md."""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
from scipy.stats import spearmanr

import lv as V
from lv import A, C
from lv_run import model_path, trials_of

NAMES = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}


def stats_of(z, steps, extra):
    """{(hateful, score, real): [sum rho, n rho, sum chosen, sum mean, sum best, n]} over candidate sets."""
    meta, F, TG, RL = z["meta"], z["F"], z["TG"], z["RL"]
    scores = {t: TG[:, i] for i, t in enumerate(V.TARGETS)}
    for c, parts in V.COMPOSITE.items():
        scores[c] = sum(V.group_z(scores[k].astype(np.float64), meta[:, 0].astype(np.int64), None) for k in parts)
    scores["halt"] = F[:, V.FEATS.index("halt")]
    for name, sc in extra.items():
        scores[name] = sc.predict(F)
    order = np.argsort(meta[:, 0], kind="stable")
    bounds = np.flatnonzero(np.diff(meta[order, 0])) + 1
    acc = {}
    for idx in np.split(order, bounds):
        if meta[idx[0], 2] >= steps or len(idx) < 3:
            continue
        hate = int(meta[idx[0], 6])
        for j, rname in enumerate(V.REAL):
            g = RL[idx, j].astype(np.float64)
            if np.isnan(g).any():
                continue
            for sname, s in scores.items():
                e = np.asarray(s[idx], dtype=np.float64)
                a = acc.setdefault((hate, sname, rname), np.zeros(6))
                if np.ptp(e) > 0 and np.ptp(g) > 0:
                    a[0] += spearmanr(e, g)[0]
                    a[1] += 1
                a[2:] += (g[int(np.argmax(e))], g.mean(), g.max(), 1)
        for sname in extra:                       # the scorer's prediction against its own label-free target
            tgt = np.asarray(scores[V.parse_variant(sname[3:])[1]][idx], dtype=np.float64)
            e = np.asarray(scores[sname][idx], dtype=np.float64)
            a = acc.setdefault((hate, sname, "target"), np.zeros(6))
            if np.ptp(e) > 0 and np.ptp(tgt) > 0:
                a[0] += spearmanr(e, tgt)[0]
                a[1] += 1
            a[2:] += (tgt[int(np.argmax(e))], tgt.mean(), tgt.max(), 1)
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sets", nargs="+", default=["O", "V"])
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--behaves", nargs="+", default=["rec_halt", "rec_random"])
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--corpora", nargs="+", default=list(C.CORPORA))
    a = ap.parse_args()
    res, lines = {}, []
    for corpus in a.corpora:
        for beh in a.behaves:
            per = []
            for seed, trial in trials_of(corpus, a.sets, C.SEEDS):
                tn = A.trial_name(trial)
                f = V.OUT / "rows" / corpus / f"{tn}__{a.split}__{beh}.npz"
                if not f.exists():
                    continue
                extra = {f"lv:{v}": joblib.load(model_path(corpus, tn, v)) for v in a.variants
                         if model_path(corpus, tn, v).exists()}
                per.append(stats_of(np.load(f), a.steps, extra))
            if not per:
                continue
            keys = sorted(set().union(*[p.keys() for p in per]))
            out = {}
            for k in keys:
                v = np.asarray([[p[k][0] / max(p[k][1], 1), p[k][2] / max(p[k][5], 1), p[k][3] / max(p[k][5], 1),
                                 p[k][4] / max(p[k][5], 1), p[k][5]] for p in per if k in p])
                out["|".join(map(str, k))] = {"spearman": float(v[:, 0].mean()), "chosen": float(v[:, 1].mean()),
                                              "mean": float(v[:, 2].mean()), "best": float(v[:, 3].mean()),
                                              "sets": float(v[:, 4].mean()), "checkpoints": len(v)}
            res[f"{corpus}|{beh}"] = out
            extra_lines = []
            snames = [s for s in ("halt",) + V.TARGETS + tuple(V.COMPOSITE) + tuple(f"lv:{v}" for v in a.variants)
                      if f"1|{s}|dll" in out]
            lines += [f"\n**{NAMES[corpus]}, {a.split}, trajectory {beh}, first {a.steps} calls, {len(per)} "
                      f"checkpoints.** Spearman with the realised gain within a candidate set; realised gain of the "
                      f"score's best candidate (dll in nats per video, dauc x100). Candidate-set mean / best: hateful "
                      f"dll {out['1|halt|dll']['mean']:+.2f} / {out['1|halt|dll']['best']:+.2f}, dauc "
                      f"{100 * out['1|halt|dauc']['mean']:+.1f} / {100 * out['1|halt|dauc']['best']:+.1f}; "
                      f"non-hateful dll {out['0|halt|dll']['mean']:+.2f} / {out['0|halt|dll']['best']:+.2f}.\n",
                      "| score | hateful: rho dll | rho dauc | chosen dll | chosen dauc | non-hateful: rho dll | "
                      "chosen dll |", "|---|---|---|---|---|---|---|"]
            for s in snames:
                if f"1|{s}|target" in out:
                    extra_lines.append(f"| {s} | {out[f'1|{s}|target']['spearman']:+.2f} | "
                                       f"{out[f'0|{s}|target']['spearman']:+.2f} |")
                h, hd, nh = out[f"1|{s}|dll"], out.get(f"1|{s}|dauc"), out.get(f"0|{s}|dll")
                lines.append(f"| {s} | {h['spearman']:+.2f} | " + ("- | " if hd is None else f"{hd['spearman']:+.2f} | ")
                             + f"{h['chosen']:+.2f} | " + ("- | " if hd is None else f"{100 * hd['chosen']:+.1f} | ")
                             + ("- | - |" if nh is None else f"{nh['spearman']:+.2f} | {nh['chosen']:+.2f} |"))
            if extra_lines:
                lines += ["\nSpearman of the scorer's prediction with its own label-free target (computed with the "
                          "cached answer) within a candidate set:\n", "| scorer | hateful | non-hateful |",
                          "|---|---|---|"] + extra_lines
    name = a.out or f"agree_{a.split}"
    (V.OUT / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    (V.OUT / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
