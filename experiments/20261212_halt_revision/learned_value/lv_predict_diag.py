"""Diagnosis: is a label-free target predictable from the state at all, or is the scorer limited by the shift between
training videos (seen by the prior network) and unseen videos?

    python experiments/20261212_halt_revision/learned_value/lv_predict_diag.py --corpora hatemm hateclipseg

For every O / V checkpoint and target: (a) the scorer fitted on TRAINING rows (lv_fit.py, gb, round 1), evaluated on
the validation rows; (b) the same model class fitted on the validation rows of half of the validation videos and
evaluated on the other half (two folds; label-free targets, so no label enters; this is a diagnosis, not a method
variant: it fits on validation answers). Statistic: mean Spearman correlation within a candidate set between the
prediction and the target computed with the cached answer, hateful / non-hateful videos, first 8 calls, rows of
rec_halt and rec_random. Also the in-sample value on the training rows from the fit record. Output:
<OUT>/predict_diag_<corpora>.json / .md."""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
from scipy.stats import spearmanr

import lv as V
from lv import A, C
from lv_run import model_path, trials_of

TARGETS = (("ref_kish", "z"), ("held_vid", "z"), ("vid", "z"), ("ref_rank", "z"), ("vid_rank", "raw"))
NAMES = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}


def val_rows(corpus, tn):
    Fs, TGs, metas, off = [], [], [], 0
    for nm in ("rec_halt", "rec_random"):
        z = np.load(V.OUT / "rows" / corpus / f"{tn}__val__{nm}.npz")
        m = z["meta"].astype(np.int64)
        m[:, 0] += off
        off = int(m[:, 0].max()) + 1
        Fs.append(z["F"]); TGs.append(z["TG"]); metas.append(m)
    return np.concatenate(Fs), np.concatenate(TGs), np.concatenate(metas)


def target_of(TG, g, name, norm):
    col = lambda k: TG[:, V.TARGETS.index(k)].astype(np.float64)
    y = sum(V.group_z(col(k), g, None) for k in V.COMPOSITE[name]) if name in V.COMPOSITE else col(name)
    return V.group_z(y, g) if norm == "z" else y


def rho(pred, y, meta, rows, steps=8):
    """mean within-set Spearman over the candidate sets among `rows`, hateful / non-hateful."""
    out = {0: [], 1: []}
    idx = np.where(rows & (meta[:, 2] < steps))[0]
    order = idx[np.argsort(meta[idx, 0], kind="stable")]
    for part in np.split(order, np.flatnonzero(np.diff(meta[order, 0])) + 1):
        if len(part) >= 3 and np.ptp(pred[part]) > 0 and np.ptp(y[part]) > 0:
            out[int(meta[part[0], 6])].append(spearmanr(pred[part], y[part])[0])
    return [float(np.mean(out[1])) if out[1] else np.nan, float(np.mean(out[0])) if out[0] else np.nan]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpora", nargs="+", default=list(C.CORPORA))
    ap.add_argument("--sets", nargs="+", default=["O", "V"])
    a = ap.parse_args()
    res, lines = {}, []
    for corpus in a.corpora:
        acc = {}
        for seed, trial in trials_of(corpus, a.sets, C.SEEDS):
            tn = A.trial_name(trial)
            F, TG, meta = val_rows(corpus, tn)
            vid = meta[:, 1]
            fold = (np.random.default_rng(0).permutation(int(vid.max()) + 1) % 2)[vid]
            for name, norm in TARGETS:
                y = target_of(TG, meta[:, 0], name, norm)
                var = f"gb.{name}.{norm}.r1"
                d = acc.setdefault(name, {"train_in": [], "train_to_val": [], "val_cross": []})
                f = model_path(corpus, tn, var)
                if f.exists():
                    d["train_in"].append(json.loads(f.with_suffix(".json").read_text())["within_set_spearman_train"])
                    d["train_to_val"].append(rho(joblib.load(f).predict(F), y, meta, np.ones(len(y), dtype=bool)))
                pred = np.empty(len(y))
                for k in (0, 1):
                    pred[fold == k] = V.fit_scorer("gb", F[fold != k], y[fold != k]).predict(F[fold == k])
                d["val_cross"].append(rho(pred, y, meta, np.ones(len(y), dtype=bool)))
            print(corpus, tn, "done", flush=True)
        res[corpus] = {n: {k: (np.nanmean(np.asarray(v), axis=0).tolist() if len(v) else None) for k, v in d.items()}
                       for n, d in acc.items()}
        lines += [f"\n**{NAMES[corpus]}: within-set Spearman between the scorer's prediction and its label-free "
                  f"target** (gb, mean over {len(trials_of(corpus, a.sets, C.SEEDS))} checkpoints; hateful / "
                  f"non-hateful videos)\n",
                  "| target | fitted on training rows, in-sample (all videos) | fitted on training rows, on "
                  "validation rows | fitted on half of the validation videos, on the other half |", "|---|---|---|---|"]
        for n, d in res[corpus].items():
            f2 = lambda v: "-" if v is None else f"{v[0]:+.2f} / {v[1]:+.2f}"
            ti = "-" if d["train_in"] is None else f"{d['train_in']:+.2f}"
            lines.append(f"| {n} | {ti} | {f2(d['train_to_val'])} | {f2(d['val_cross'])} |")
    name = "predict_diag_" + "_".join(a.corpora)
    (V.OUT / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    (V.OUT / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
