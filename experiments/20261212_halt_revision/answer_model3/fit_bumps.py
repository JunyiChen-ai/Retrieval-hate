"""Exploratory fit (README.md section 5): do the answers of NON-hateful videos have a local structure of their own?
On the non-hateful training videos (video labels only) two models of all cached answers of a video are compared by
maximum marginal likelihood:
  A. offset only (am3 stage 1): every node in state 0, eta = beta_0 u + sigma_0 z;
  B. offset + runs: a two-state Markov chain over the seconds marks "elevated" seconds (free transition probabilities,
     stationary start); a node containing an elevated second answers with eta = beta_0 u + sigma_0 z + alpha_e.
     Exact likelihood: ctree._up per class (the chain summed out on the tree).
Reported: log-likelihood per answer of A and B on the training negatives and (held out) on the validation and test
negatives, alpha_e, the chain (share of elevated seconds, mean run length).

    python fit_bumps.py --corpus hatemm
Output: runs/20261212_halt_revision/answer_model3/fit/bumps_<corpus>.json"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket

import numpy as np
import torch
import torch.nn.functional as F

import am3
import common as C
import fits
from common import ctree, qtree


class FreeChain:
    closed, zero_inflated, normalized = False, False, False

    def __init__(self, logit01, logit10):
        self.l01, self.l10 = logit01, logit10

    def logA_for(self, forest):
        return torch.stack([torch.stack([F.logsigmoid(-self.l01), F.logsigmoid(self.l01)]),
                            torch.stack([F.logsigmoid(self.l10), F.logsigmoid(-self.l10)])])

    def logpi(self):
        p01, p10 = torch.sigmoid(self.l01), torch.sigmoid(self.l10)
        return torch.log(torch.stack([p10, p01]) / (p01 + p10))


def chunks(cp, rows, chunk=64):
    rows = sorted(rows, key=lambda r: r["T"])
    out = []
    for i in range(0, len(rows), chunk):
        rs = rows[i:i + chunk]
        Ts = [r["T"] for r in rs]
        fo = ctree.Forest(Ts, max(Ts))
        nid = np.concatenate([np.asarray([qtree.tree(r["T"])["index"][(int(a), int(b))] for a, b in zip(r["a"], r["b"])],
                                         dtype=np.int64) + int(fo.offs[j]) for j, r in enumerate(rs)])
        out.append({"fo": fo, "nid": torch.as_tensor(nid), "o": torch.as_tensor(np.concatenate([r["o"] for r in rs])),
                    "u": torch.as_tensor(np.concatenate([r["u"] for r in rs])), "Tm": max(Ts)})
    return out


def loglik(P, alpha_e, chain, z, logw, chs):
    """Sum over videos of log P(answers) under model B (alpha_e None: model A)."""
    tot, n = 0.0, 0
    for c in chs:
        eta = (P["beta"][0] * c["u"])[None, :] + P["sigma"][0] * z[:, None]                 # C, n
        def lev(e):
            cum = torch.sigmoid(P["tau"][None, None, :] - e[..., None])
            one, zero = torch.ones_like(cum[..., :1]), torch.zeros_like(cum[..., :1])
            p = torch.cat([cum, one], -1) - torch.cat([zero, cum], -1)
            return torch.log(p.clamp(min=1e-12)).gather(2, c["o"][None, :, None].expand(len(z), -1, 1)).squeeze(-1)
        l0 = lev(eta)                                                                      # C, n
        fo = c["fo"]
        if alpha_e is None:
            per = torch.zeros(len(z), fo.B, dtype=torch.float64).index_add(1, fo.node_video[c["nid"]], l0)
        else:
            l1 = lev(eta + alpha_e)
            S = torch.zeros(fo.B, c["Tm"], dtype=torch.float64)
            per = []
            for k in range(len(z)):
                A3 = torch.zeros(fo.N, 3, dtype=torch.float64).index_put(
                    (c["nid"],), torch.stack([l0[k], l0[k], l1[k]], 1))
                v1, w0, lp0 = ctree._up(fo, S, A3, chain)
                per.append(torch.logaddexp(v1, w0 + lp0))
            per = torch.stack(per)
        tot = tot + torch.logsumexp(per + logw[:, None], 0).sum()
        n += len(c["o"])
    return tot, n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--classes", type=int, default=9)
    ap.add_argument("--max-train", type=int, default=450, help="at most this many training negatives (first in order)")
    ap.add_argument("--tag", default="bumps")
    a = ap.parse_args()
    torch.set_num_threads(1)
    (C.OUT / "fit").mkdir(parents=True, exist_ok=True)
    (C.OUT / f"run_bumps_{a.corpus}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), vars(a), flush=True)
    cp = C.Corpus(a.corpus, features=False)
    tr = fits.neg_train(cp)[:a.max_train]
    raw, i1 = am3.fit_stage1("ord", a.classes, tr)
    P = {k: v.detach() for k, v in am3._make("ord", raw).items()}
    z, logw = (torch.as_tensor(x) for x in am3.gh(a.classes))
    sets = {"train": chunks(cp, tr), "val": chunks(cp, fits.split_rows(cp, "val", hateful=False)),
            "test": chunks(cp, fits.split_rows(cp, "test", hateful=False))}
    res = {"corpus": a.corpus, "classes": a.classes, "n_train_neg": len(tr), "A": {}, "B": {}}
    with torch.no_grad():
        for sp, ch in sets.items():
            t, n = loglik(P, None, None, z, logw, ch)
            res["A"][sp] = float(t) / n
    print("A", res["A"], flush=True)
    # model B: re-fit sigma_0, beta_0, tau together with alpha_e and the chain
    v = {"t0": raw["t0"].clone().requires_grad_(True), "dt": raw["dt"].clone().requires_grad_(True),
         "b0": raw["beta"][0].clone().requires_grad_(True), "rs": raw["rsigma"][0].clone().requires_grad_(True),
         "ae": torch.tensor(1.0, dtype=torch.float64, requires_grad=True),
         "l01": torch.tensor(-4.0, dtype=torch.float64, requires_grad=True),
         "l10": torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)}

    def PB():
        return {"tau": am3._tau(v["t0"], v["dt"]), "beta": torch.stack([v["b0"]] * 3),
                "sigma": torch.stack([F.softplus(v["rs"])] * 3)}
    am3._lbfgs(list(v.values()), lambda: -loglik(PB(), v["ae"], FreeChain(v["l01"], v["l10"]), z, logw, sets["train"])[0],
               max_iter=150)
    with torch.no_grad():
        for sp, ch in sets.items():
            t, n = loglik(PB(), v["ae"], FreeChain(v["l01"], v["l10"]), z, logw, ch)
            res["B"][sp] = float(t) / n
        p01, p10 = float(torch.sigmoid(v["l01"])), float(torch.sigmoid(v["l10"]))
        res["B_params"] = {"alpha_e": float(v["ae"]), "sigma0": float(F.softplus(v["rs"])), "beta0": float(v["b0"]),
                           "p01": p01, "p10": p10, "share_elevated": p01 / (p01 + p10), "mean_run_seconds": 1.0 / p10,
                           "sigma0_A": float(P["sigma"][0])}
    print("B", res["B"], res["B_params"], flush=True)
    (C.OUT / "fit" / f"bumps_{a.corpus}.json").write_text(json.dumps(res, indent=1) + "\n")
    print("DONE", a.corpus, flush=True)


if __name__ == "__main__":
    main()
