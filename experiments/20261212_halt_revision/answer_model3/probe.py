"""Diagnostic (reads test labels and unasked answers; never part of a method): does the policy's score predict the
realised localisation gain? On the adaptive trajectory of every hateful test video, at each of the first 8 steps, the
cached answer of EVERY candidate node is added in turn to the answers read so far and the exact posterior recomputed
(under the same answer model); realised gain of a candidate = change of the per-second label log-likelihood, and
change of the video's ROC-AUC (videos with both classes of seconds). Recorded per (video, step): Spearman correlation
over the candidates between the score and each gain, and the gains of the chosen / average / best candidate.
This is the probe of adaptive_policy/policies.py (halt_probe), here for any answer model of this study.

    python probe.py --corpus hatemm --specs ck ord9L [--sets O]
Output: <corpus>/<trial>__<spec>.probe.json"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch

import common as C
import fits
import mixpolicy as MP
import replay as RP

MAX_NODES = 150000


def loglik_labels(post, y):
    q = np.clip(post, 1e-6, 1.0 - 1e-6)
    return (y[None] * np.log(q) + (1.0 - y[None]) * np.log1p(-q)).sum(1)


def auc_rows(post, y):
    n1 = float(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(len(post), np.nan)
    rk = rankdata(post, axis=1)
    return (rk[:, y > 0].sum(1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def realised(x, cp, chain, logw):
    """(n_cand, T) posterior after each candidate's cached answer is added."""
    T, tr = x.T, x.vt.tr
    nn = len(tr["a"])
    K = x.A3K.shape[0]
    s = x.inf.S[x.b, :T]
    g = x.inf.G[x.b]
    phi = None if x.inf.PHI is None else x.inf.PHI[x.off:x.off + nn]
    base = x.A3K[:, x.off:x.off + nn]                                  # K, nn, 3
    ans = cp.answers[x.vid]
    n = len(x.cand)
    post = np.empty((n, T))
    per = max(1, MAX_NODES // (nn * K))
    for st in range(0, n, per):
        Bc = min(per, n - st)
        A = base[:, None].repeat(1, Bc, 1, 1)                          # K, Bc, nn, 3
        for i, node in enumerate(x.nodes[st:st + Bc]):
            o = ans.get((int(tr["a"][node]), int(tr["b"][node])))
            if o is not None:
                A[:, i, node] = torch.as_tensor(x.tabs[:, x.qpos[int(node)], :, int(np.asarray(o)[0])])
        inf = MP.Inference([T] * Bc, s[None].expand(Bc, T).contiguous(), g.expand(Bc).contiguous(),
                           None if phi is None else phi.repeat(Bc), chain, K, logw)
        p = inf(A.reshape(K, Bc * nn, 3))[1]
        post[st:st + Bc] = p
    return post


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--specs", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["O"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    torch.set_num_threads(1)
    od = C.OUT / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    pi, pn = (int(x) for x in a.part.split("/"))
    (C.OUT / f"run_{a.tag}_{a.corpus}_{pi}of{pn}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), vars(a), flush=True)
    ts = C.trial_sets(a.corpus)
    trials = []
    for s in a.seeds:
        for name in a.sets:
            if (s, ts[name][s]) not in trials:
                trials.append((s, ts[name][s]))
    trials = [t for i, t in enumerate(trials) if i % pn == pi]
    cp = C.Corpus(a.corpus)
    vids = [v for v in cp.vids["test"] if v in cp.hate["test"]]
    for seed, trial in trials:
        tname = C.trial_name(trial)
        todo = [s for s in a.specs if not (od / f"{tname}__{s}.probe.json").exists()]
        if not todo:
            continue
        loaded = cp.load(trial)
        chain = loaded[3]
        for spec in todo:
            mw = fits.build(cp, spec, loaded)
            model = mw[0]
            assert model.neg_chain is None, "probe.py: three-state models only"
            rec = []

            def hook(x):
                y = np.asarray(cp.gt["test"][x.vid], dtype=np.float64)
                post = realised(x, cp, chain, model.logw)
                p0 = np.asarray(x.p, dtype=np.float64)[None]
                g_ll = loglik_labels(post, y) - float(loglik_labels(p0, y)[0])
                g_auc = auc_rows(post, y) - float(auc_rows(p0, y)[0])
                e = np.asarray(x.e, dtype=np.float64)

                def sp(g):
                    ok = len(e) >= 3 and np.ptp(e) > 0 and not np.isnan(g).any() and np.ptp(g) > 0
                    return float(spearmanr(e, g)[0]) if ok else float("nan")
                has_auc = not np.isnan(g_auc).all()
                rec.append((x.step, x.T, len(e), sp(g_ll), sp(g_auc), float(g_ll[x.j]), float(g_ll.mean()),
                            float(g_ll.max()), float(g_auc[x.j]) if has_auc else np.nan,
                            float(g_auc.mean()) if has_auc else np.nan, float(g_auc.max()) if has_auc else np.nan))
            RP.run(cp, loaded, mw, vids, 8, "frame_eig_chain", hook=hook)
            R = np.asarray(rec, dtype=np.float64)
            cols = ("step", "T", "n_cand", "spearman_ll", "spearman_auc", "ll_chosen", "ll_mean", "ll_best",
                    "auc_chosen", "auc_mean", "auc_best")
            res = {"trial": str(trial.relative_to(C.ROOT)), "spec": spec, "corpus": a.corpus, "n_videos": len(vids),
                   "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
                   "mean": {c: float(np.nanmean(R[:, i])) for i, c in enumerate(cols)},
                   "by_step": {str(int(s_)): {c: float(np.nanmean(R[R[:, 0] == s_][:, i])) for i, c in enumerate(cols)}
                               for s_ in np.unique(R[:, 0])}}
            (od / f"{tname}__{spec}.probe.json").write_text(json.dumps(res, indent=1) + "\n")
            print(a.corpus, tname, spec, json.dumps({k: round(v, 4) for k, v in res["mean"].items()}), flush=True)
    print("DONE", a.corpus, a.tag, flush=True)


if __name__ == "__main__":
    main()
