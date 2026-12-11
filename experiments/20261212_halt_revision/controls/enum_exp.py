"""Reviewer control 2 (README.md): HALT's closed-form frame-level score against the enumerated one.

For a candidate node n with the answers D read so far, the enumerated per-second information is
    I_t(n) = H(p_t) - sum_o P(o_n = o | D) H(P(y_t = 1 | D, o_n = o)),      p_t = P(y_t = 1 | D),
where each of the O = 8 answer bins o is written into the node's log-likelihood row and the exact tree inference
(ctree.marginals) is run again (one inference per candidate and bin; nothing is approximated). Two scores from it:
    enum_sum(n)   = sum over all seconds t of I_t(n)                                  (the plain frame-level EIG)
    enum_chain(n) = N_eff(L_in) / L_in  sum_{t in n} I_t + N_eff(L_out) / L_out  sum_{t not in n} I_t,
                    N_eff(L) = 1 + (L - 1) r   (HALT's weighting with the enumerated per-second information)
HALT's score (cpolicy._frame_eig_chain) replaces I_t by a closed form: exact for the seconds inside n, and for the
seconds outside n it only uses the change of P(G = 1) (the chain correlation across the node's border is dropped).
`halt_len` is the same closed form with the plain sum (count="length"), the direct counterpart of enum_sum.

One run per (checkpoint, drive): drive = which score chooses the question (halt, enum_sum, enum_chain); the candidate
set at every step is the one the official wave rule leaves (cpolicy.run_batch plan="wave"), 8 calls. In the run driven
by halt every step also records, on the same candidates: Spearman correlation, top-1 / top-3 agreement, the share of
the best enumerated value that HALT's choice reaches, and the time each score took.

    python experiments/20261212_halt_revision/controls/enum_exp.py --corpus hatemm --drive halt
Output: runs/20261212_halt_revision/controls/enum/<corpus>/seed<s>_<trial>__<drive>.json (+ .steps.npz for halt)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket
import time

import numpy as np
from scipy.stats import spearmanr
import torch

import common as C
from common import cpolicy
from qtl import ctree

K = 8
MAX_NODES = 250000                                # tree nodes per batched inference (memory bound)
_FORESTS = {}


def _forest(T, B):
    if (T, B) not in _FORESTS:
        if len(_FORESTS) > 64:
            _FORESTS.clear()
        _FORESTS[(T, B)] = ctree.Forest([T] * B, T)
    return _FORESTS[(T, B)]


def enumerate_info(x):
    """(n_cand, T) per-second information I_t(n) of every candidate, by enumeration of the answer bins; and the
    largest |sum_o P(o) P(y_t = 1 | D, o) - p_t| (0 up to rounding when the enumeration is consistent)."""
    T, tr, off = x.T, x.vt.tr, x.off
    nn = len(tr["a"])
    s, g = x.S[x.b, :T], x.G[x.b]
    A3v = x.A3[off:off + nn]
    phi = None if x.PHI is None else x.PHI[off:off + nn]
    table = x.asker.table[x.cand]                                      # n, 3, O: log P(o | s)
    n, _, O = table.shape
    Po = np.einsum("ns,nso->no", x.w, x.asker.po_s[x.cand])            # P(o_n = o | D)
    post = np.empty((n, O, T))
    per = max(1, MAX_NODES // nn)
    for st in range(0, n * O, per):
        B = min(per, n * O - st)
        k = st + np.arange(B)
        ii, oo = k // O, k % O
        A3 = A3v.repeat(B, 1)
        rows = torch.as_tensor(np.arange(B) * nn + x.nodes[ii])
        assert float(A3[rows].abs().max()) == 0.0, "a candidate already has an answer row"
        A3[rows] = torch.as_tensor(table[ii, :, oo], dtype=torch.float64)
        _, _, pp = ctree.marginals(_forest(T, B), s[None].expand(B, T).contiguous(), g.expand(B).contiguous(), A3,
                                   x.chain, None if phi is None else phi.repeat(B))
        post[ii, oo] = pp.numpy()
    p = np.asarray(x.p, dtype=np.float64)
    info = cpolicy._bin_entropy(p)[None] - (Po[:, :, None] * cpolicy._bin_entropy(post)).sum(1)
    dev = float(np.abs((Po[:, :, None] * post).sum(1) - p[None]).max())
    return info, dev


def enum_scores(x, r):
    info, dev = enumerate_info(x)
    tr = x.vt.tr
    a, b = tr["a"][x.nodes], tr["b"][x.nodes]
    cs = np.concatenate([np.zeros((len(a), 1)), np.cumsum(info, axis=1)], axis=1)
    rows = np.arange(len(a))
    s_in = cs[rows, b] - cs[rows, a]
    s_out = cs[:, -1] - s_in
    L = np.maximum(b - a, 1).astype(np.float64)
    L_out = np.maximum(x.T - (b - a), 1).astype(np.float64)
    not_root = ~((a == 0) & (b == x.T))
    chain = s_in / L * (1.0 + (L - 1.0) * r) + np.where(not_root, s_out / L_out * (1.0 + (L_out - 1.0) * r), 0.0)
    return s_in + s_out, chain, dev


def _top(e, k):
    return set(np.argsort(-e, kind="stable")[:k].tolist())


def _pair(e1, e2):
    """Spearman, top-1 agreement, top-3 overlap share, argmax of e1 inside the top 3 of e2, and e2 of e1's choice as
    a share of the best e2 (how much of the reference value the first score's choice reaches)."""
    n = len(e1)
    rho = float(spearmanr(e1, e2)[0]) if n >= 3 and np.ptp(e1) > 0 and np.ptp(e2) > 0 else np.nan
    j1, j2 = int(np.argmax(e1)), int(np.argmax(e2))
    k = min(3, n)
    return [rho, float(j1 == j2), len(_top(e1, k) & _top(e2, k)) / k, float(j1 in _top(e2, k)),
            float(e2[j1] / e2[j2]) if e2[j2] > 0 else np.nan]


PAIRS = (("halt", "enum_chain"), ("halt_len", "enum_sum"), ("halt", "enum_sum"), ("node_eig", "enum_sum"),
         ("enum_chain", "enum_sum"))
PAIR_COLS = ("spearman", "top1", "top3_overlap", "top1_in_top3", "value_share")


class Scorer:
    def __init__(self, r, drive, timed):
        self.r, self.drive, self.timed, self.rows, self.max_dev = r, drive, timed, [], 0.0

    def __call__(self, x):
        if self.drive != "halt" or self.timed:
            t0 = time.perf_counter()
            e_sum, e_chain, dev = enum_scores(x, self.r)
            t_enum = time.perf_counter() - t0
            self.max_dev = max(self.max_dev, dev)
        if self.drive == "enum_sum":
            return e_sum
        if self.drive == "enum_chain":
            return e_chain
        t0 = time.perf_counter()
        e_halt = cpolicy._frame_eig_chain(x.asker.po_s[x.cand], x.vt.tr, x.nodes, x.p, x.pG, x.mm, self.r)
        t_halt = time.perf_counter() - t0
        if self.timed:
            t0 = time.perf_counter()
            e_node = x.asker.eig(x.cand, x.w)
            t_node = time.perf_counter() - t0
            t0 = time.perf_counter()                                   # the exact posterior every policy needs per step
            nn = len(x.vt.tr["a"])
            ctree.marginals(_forest(x.T, 1), x.S[x.b:x.b + 1, :x.T].contiguous(), x.G[x.b:x.b + 1],
                            x.A3[x.off:x.off + nn], x.chain, None if x.PHI is None else x.PHI[x.off:x.off + nn])
            t_post = time.perf_counter() - t0
            e_len = cpolicy._frame_eig_chain(x.asker.po_s[x.cand], x.vt.tr, x.nodes, x.p, x.pG, x.mm, self.r,
                                             count="length")
            sc = {"halt": e_halt, "halt_len": e_len, "node_eig": e_node, "enum_sum": e_sum, "enum_chain": e_chain}
            row = [x.step, x.T, len(x.cand), t_node, t_halt, t_enum, t_post]
            for p1, p2 in PAIRS:
                row += _pair(sc[p1], sc[p2])
            self.rows.append((x.vid, row))
        return e_halt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--drive", choices=("halt", "enum_sum", "enum_chain"), required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    assert a.device == "cpu"
    torch.set_num_threads(a.threads)
    od = C.OUT / "enum" / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"run_enum_{a.corpus}_{a.drive}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, a.drive,
          flush=True)
    cp = C.Corpus(a.corpus)
    vids = cp.vids                                                     # every test video (the "sample" is the full set)
    (od / "videos.json").write_text(json.dumps(vids) + "\n")
    for seed, (trial, stored) in C.o_trials(a.corpus).items():
        name = f"seed{seed}_{trial.name}"
        fout = od / f"{name}__{a.drive}.json"
        if fout.exists():
            continue
        t0 = time.time()
        loaded = cp.load(trial, a.device)
        chain = loaded[3]
        r = cpolicy._chain_switch_rate(chain)
        scorer = Scorer(r, a.drive, timed=a.drive == "halt")
        runs = C.run_policy(cp, loaded, vids, K, a.device, order=scorer, plan="wave")
        res = {"trial": str(trial.relative_to(C.ROOT)), "seed": seed, "corpus": a.corpus, "drive": a.drive,
               "n_videos": len(vids), "host": socket.gethostname(), "threads": a.threads,
               "created": datetime.now().astimezone().isoformat(), "switch_rate": r,
               "max_martingale_deviation": scorer.max_dev, "stored_halt_test_at_8": stored,
               "budgets": {str(B): C.evaluate(cp, runs, vids, B) for B in (0, K)}}
        if scorer.rows:
            M = np.asarray([row for _, row in scorer.rows], dtype=np.float64)
            cols = ["step", "T", "n_cand", "t_node_eig", "t_halt", "t_enum", "t_posterior"] + [
                f"{p1}~{p2}:{c}" for p1, p2 in PAIRS for c in PAIR_COLS]
            np.savez_compressed(od / f"{name}__{a.drive}.steps.npz", rows=M, cols=np.asarray(cols),
                                vids=np.asarray([v for v, _ in scorer.rows]))
            agg = {"n_rows": int(len(M)), "all": {c: float(np.nanmean(M[:, i])) for i, c in enumerate(cols) if i >= 2},
                   "by_step": {str(int(s)): {c: float(np.nanmean(M[M[:, 0] == s][:, i]))
                                             for i, c in enumerate(cols) if i >= 2}
                               for s in np.unique(M[:, 0])},
                   "n_spearman_defined": int(np.isfinite(M[:, cols.index("halt~enum_chain:spearman")]).sum())}
            res["agreement"] = agg
        res["seconds"] = time.time() - t0
        fout.write_text(json.dumps(res, indent=1) + "\n")
        b = res["budgets"][str(K)]
        print(f"{a.corpus} {name} {a.drive} {time.time() - t0:.0f}s | K=8 AP {b['pooled_ap']:.4f} ROC "
              f"{b['pooled_roc']:.4f} W {b['within_roc']:.4f} | dev {scorer.max_dev:.2e}", flush=True)
    print("DONE", a.corpus, a.drive, flush=True)


if __name__ == "__main__":
    main()
