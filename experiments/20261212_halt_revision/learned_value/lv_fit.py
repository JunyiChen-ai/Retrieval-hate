"""Fit the scorers (README step 3) on the rows of TRAINING videos recorded by lv_run.py --split train.

    python experiments/20261212_halt_revision/learned_value/lv_fit.py --corpus hatemm --sets O V \
        --variants gb.ref_kish.z.r1 ridge.ref_kish.z.r1 ...

Variant <model>.<target>.<norm>.r<round>: model gb (HistGradientBoostingRegressor) | ridge; target one of lv.TARGETS
(label-free); norm raw | z (standardised within the candidate set); round 1 = rows of HALT's and the random
trajectory, round 2 = these plus the rows along the round-1 scorer's own trajectory (rec_lv:<variant with r1>).
One model per checkpoint: <OUT>/models/<corpus>/seed<s>_trial<k>__<variant>.joblib and a .json with the fit record
(rows, candidate sets, R^2 on the training rows, mean within-set Spearman on the training rows). No per-second label
is read here: the rows of the training split carry none (their realised-gain columns are NaN, asserted)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket

import joblib
import numpy as np
from scipy.stats import spearmanr

import lv as V
from lv import A, C
from lv_run import model_path, trials_of


def load_rows(corpus, tname, variant):
    model, target, norm, rnd = V.parse_variant(variant)
    names = ["rec_halt", "rec_random"]
    if rnd == 2:
        names.append("rec_lv-" + ".".join([model, target, norm, "r1"]))
    Fs, ys, gs, off = [], [], [], 0
    for nm in names:
        z = np.load(V.OUT / "rows" / corpus / f"{tname}__train__{nm}.npz")
        assert list(z["feats"]) == list(V.FEATS) and list(z["targets"]) == list(V.TARGETS)
        assert np.isnan(z["RL"]).all(), "training rows must not carry realised (label) gains"
        Fs.append(z["F"])
        g_ = z["meta"][:, 0].astype(np.int64)
        col = lambda k: z["TG"][:, V.TARGETS.index(k)].astype(np.float64)
        ys.append(sum(V.group_z(col(k), g_, None) for k in V.COMPOSITE[target]) if target in V.COMPOSITE
                  else col(target))
        gs.append(g_ + off)
        off = int(gs[-1].max()) + 1
    F, y, g = np.concatenate(Fs), np.concatenate(ys), np.concatenate(gs)
    return F, (V.group_z(y, g) if norm == "z" else y), g, names


def within_rho(pred, y, g, max_sets=3000):
    order = np.argsort(g, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(g[order])) + 1)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(parts), min(max_sets, len(parts)), replace=False)
    rs = [spearmanr(pred[parts[i]], y[parts[i]])[0] for i in pick
          if len(parts[i]) >= 3 and np.ptp(pred[parts[i]]) > 0 and np.ptp(y[parts[i]]) > 0]
    return float(np.mean(rs)) if rs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["O", "V"], choices=["O", "V", "ALL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--tag", default="fit")
    a = ap.parse_args()
    md = V.OUT / "models" / a.corpus
    md.mkdir(parents=True, exist_ok=True)
    (V.OUT / f"run_{a.tag}_{a.corpus}_{'-'.join(map(str, a.seeds))}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), a.corpus, a.variants, flush=True)
    for seed, trial in trials_of(a.corpus, a.sets, a.seeds):
        tn = A.trial_name(trial)
        for v in a.variants:
            f = model_path(a.corpus, tn, v)
            if f.exists():
                continue
            F, y, g, names = load_rows(a.corpus, tn, v)
            est = V.fit_scorer(V.parse_variant(v)[0], F, y)
            pred = est.predict(F)
            rec = {"variant": v, "trial": tn, "corpus": a.corpus, "rows_from": names, "rows": int(len(y)),
                   "candidate_sets": int(len(np.unique(g))), "r2_train": float(1.0 - ((pred - y) ** 2).sum() / max(
                       ((y - y.mean()) ** 2).sum(), 1e-300)), "within_set_spearman_train": within_rho(pred, y, g),
                   "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat()}
            joblib.dump(est, f)
            f.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n")
            print(tn, v, f"rows {rec['rows']} sets {rec['candidate_sets']} R2 {rec['r2_train']:.3f} "
                         f"rho {rec['within_set_spearman_train']:.3f}", flush=True)
    print("DONE", a.corpus, a.tag, a.seeds, flush=True)


if __name__ == "__main__":
    main()
