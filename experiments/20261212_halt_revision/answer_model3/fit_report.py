"""Step 0 (README.md section 3): fit the candidate answer models on one corpus and report, as diagnostics,
  - the fitted parameters (labelled stage 2; label-free stage 2 on the seed's O checkpoint, started from the neutral
    initial values, for the identifiability comparison);
  - held-out log-likelihood per answer of the TEST answers given the true node states (test labels are read here to
    MEASURE the fit of a model; they never enter a fit), next to the checkpoint's two-state table;
  - model-implied and empirical mean answer level per state;
  - the per-video posterior mean of the class variable z on test, by video label (normality / scale check).

    python fit_report.py --corpus hatemm [--specs ord1L ord7L tilt1L tilt7L] [--free ord7U] [--seed 234]
Output: runs/20261212_halt_revision/answer_model3/fit/<corpus>.json"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket

import numpy as np
import torch

import am3
import common as C
import fits


def level_means(cp, model, split):
    out = {}
    z, logw = torch.as_tensor(model.z), torch.as_tensor(model.logw)
    for name, hateful in (("neg", False), ("pos", True)):
        rows = fits.split_rows(cp, split, hateful=hateful)
        if not rows:
            continue
        o, u, s, vi, nv = am3._pack(rows)
        with torch.no_grad():
            lp = am3.rows(model.kind, model._Pt(), u, z)                              # C, n, 3, L
            pm = (torch.exp(lp) * torch.exp(logw)[:, None, None, None]).sum(0)        # n, 3, L class-marginal
            exp_lev = (pm[torch.arange(len(o)), s] * torch.arange(am3.L)).sum(1).numpy()
            ll = lp[:, torch.arange(len(o)), s, o]
            per = torch.zeros(len(z), nv, dtype=ll.dtype).index_add(1, vi, ll) + logw[:, None]
            pz = torch.softmax(per, 0)
            zbar = (pz * z[:, None]).sum(0).numpy()
        for st in np.unique(s.numpy()):
            k = s.numpy() == st
            out[f"state{st}"] = {"n": int(k.sum()), "mean_level": float(o.numpy()[k].mean()),
                                 "model_mean_level": float(exp_lev[k].mean())}
        out[f"zbar_{name}"] = {"mean": float(zbar.mean()), "sd": float(zbar.std()),
                               "q": [float(x) for x in np.quantile(zbar, [.05, .25, .5, .75, .95])]}
    return out


def ck_heldout(cp, am, split):
    out = {}
    for name, hateful in (("neg", False), ("pos", True)):
        rows = fits.split_rows(cp, split, hateful=hateful)
        if not rows:
            continue
        o = np.concatenate([r["o"] for r in rows]); s = np.concatenate([r["state"] for r in rows])
        ln = np.concatenate([r["b"] - r["a"] for r in rows]).astype(np.float64)
        with torch.no_grad():
            ll = am.loglik(torch.as_tensor(o)[:, None], torch.as_tensor(ln)).double().numpy()
        out[name] = {"ll_per_answer": float(ll[np.arange(len(o)), s].mean()), "n_answers": int(len(o))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--specs", nargs="+", default=["ord1L", "ord9L", "ord9Ls", "ord41L", "tilt9L", "tilt9Ls", "ord9Lt"])
    ap.add_argument("--free", nargs="*", default=["ord9U", "ord9Us"])
    ap.add_argument("--seed", type=int, default=234)
    ap.add_argument("--tag", default="fit")
    a = ap.parse_args()
    assert not any(x.startswith("ordf") for x in a.specs + a.free), "fit_report.py: three-state kinds only"
    torch.set_num_threads(1)
    od = C.OUT / "fit"
    od.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"run_fit_{a.corpus}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), a, flush=True)
    cp = C.Corpus(a.corpus)
    res = {"corpus": a.corpus, "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
           "n_videos": {sp: {"neg": sum(cp.labels[v] != 1 for v in cp.vids[sp]), "pos": len(cp.hate[sp])}
                        for sp in ("val", "test")},
           "n_train_neg": len(fits.neg_train(cp)), "models": {}}
    trial = C.trial_sets(a.corpus)["O"][a.seed]
    loaded = cp.load(trial)
    res["checkpoint"] = str(trial.relative_to(C.ROOT))
    res["models"]["ck"] = {"heldout_test": ck_heldout(cp, loaded[2], "test"), "heldout_val": ck_heldout(cp, loaded[2], "val")}
    print("ck", json.dumps(res["models"]["ck"]), flush=True)
    for spec in a.specs + a.free:
        m, abc = fits.build(cp, spec, loaded)
        r = {"abc": list(abc), "P": {k: np.round(v, 4).tolist() for k, v in m.P.items()}, "info": m.info,
             "heldout_test": fits.heldout(cp, m, "test"), "heldout_val": fits.heldout(cp, m, "val"),
             "levels_test": level_means(cp, m, "test"), "levels_val": level_means(cp, m, "val")}
        res["models"][spec] = r
        print(spec, json.dumps(r), flush=True)
        (od / f"{a.corpus}.json").write_text(json.dumps(res, indent=1) + "\n")
    print("DONE", a.corpus, flush=True)


if __name__ == "__main__":
    main()
