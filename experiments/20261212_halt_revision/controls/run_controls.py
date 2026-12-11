"""Reviewer controls 1, 3, 4, 5 (README.md): CPU replays of the official revision-7 checkpoints (tag O, one per seed)
on the cached VLM answers, test split, no retraining. Every variant goes through cpolicy.run_batch (the official policy
and exact tree inference); a variant changes only the arguments listed in VARIANTS / make_variant.

    python experiments/20261212_halt_revision/controls/run_controls.py --corpus hatemm --variants halt oneshot ...

Output: runs/20261212_halt_revision/controls/<corpus>/seed<s>_<trial>__<variant>.json (metrics per budget) and
..__<variant>.asked.json (per video the intervals asked, in order, first 16)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket
import time

import numpy as np
import torch

import common as C
from common import cpolicy
from qtl import qtree

BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, C.FULL)
N_RANDOM = 5

# name -> (largest budget run, budgets reported)
SPEC = {
    "halt": (C.FULL, BUDGETS),                      # the method: order frame_eig_chain, plan wave, fitted (a, b, c)
    "halt_callable": (16, (0, 8, 16)),              # the same score through the callable-order hook (must equal halt)
    "node_eig": (16, (0, 8, 16)),                   # greedy node-level EIG, no plan (paper Table 3 "Node EIG")
    "uniform8": (8, (8,)), "uniform16": (16, (16,)),
    "uniform8_fill": (8, (8,)), "uniform16_fill": (16, (16,)),
    **{f"random_r{i}": (16, (8, 16)) for i in range(N_RANDOM)},
    "oneshot": (16, (8, 16)),
    "oneshot_joint8": (8, (8,)), "oneshot_joint16": (16, (16,)),
    "nowave": (16, (8, 16)),
    "disjoint_only": (C.FULL, (8, 16, C.FULL)),
    "temper_0.5": (C.FULL, (8, 16, 32, 64, C.FULL)),
    "temper_0.75": (C.FULL, (8, 16, 32, 64, C.FULL)),
    "temper_1.0": (C.FULL, (8, 16, 32, 64, C.FULL)),
    "count_length": (16, (8, 16)), "count_one": (16, (8, 16)),
    "c1": (16, (0, 8, 16)),                         # prior weights (a, b, 1): only the shape weight c switched off
    "noweight": (16, (0, 8, 16)),                   # prior weights (1, 0, 1): the prior as the network gives it; equal
    # to c1 on the revision-7 checkpoints (their fitted a = 1, b = 0), so not in the launch script
}


def uniform_nodes(T, K, fill):
    """Uniform + Tree question set of a video of T seconds for budget K (a power of two): the 2^d = K equal-length
    disjoint windows that are the tree's nodes of depth d = log2 K (lengths floor or ceil of T / K). When some of
    them are shorter than the 4 s a question needs, the deepest shallower depth whose nodes are all queryable is
    used instead (qtree.depth_nodes), so short videos get fewer than K questions. fill: add the nodes of the next
    shallower depths (deepest first, left to right) until K questions or the root is reached."""
    d = int(round(np.log2(K)))
    assert 2 ** d == K
    tr = qtree.tree(T)
    nodes = [int(n) for n in qtree.depth_nodes(T, min(d, int(tr["depth"].max())))]   # depth d may not exist (T < K)
    if fill and len(nodes) < K and len(nodes) > 0:
        dd = int(tr["depth"][nodes[0]]) - 1
        while dd >= 0 and len(nodes) < K:
            nodes += [int(n) for n in np.where(tr["depth"] == dd)[0]][:K - len(nodes)]
            dd -= 1
    return [n for n in nodes if tr["queryable"][n]]


class OneShot:
    """Callable order: the HALT score (cpolicy._frame_eig_chain, chain count) of every queryable node under the
    posterior BEFORE any call, computed once per video at its first step and returned unchanged at every later step.
    joint_K > 0: the at most joint_K pairwise disjoint nodes with the largest total initial score
    (cpolicy._plan_disjoint, exact dynamic programme on the tree) get a constant bonus larger than any score, so they
    are asked first. The plan can hold fewer than joint_K nodes: when a video has fewer disjoint queryable nodes, and
    also when a parent's score exceeds the sum of its children's (the programme then keeps the parent). The remaining
    calls follow the sequential one-shot rule."""

    def __init__(self, switch_rate, joint_K=0):
        self.r, self.joint_K, self.cache = switch_rate, int(joint_K), {}

    def __call__(self, x):
        if x.vid not in self.cache:
            assert x.step == 0 and len(x.cand) == len(x.asker.q), "the first call must see every queryable node"
            e = cpolicy._frame_eig_chain(x.asker.po_s, x.vt.tr, x.asker.q, x.p, x.pG, x.m_all[x.off + x.asker.q],
                                         self.r)
            if self.joint_K:
                sel = cpolicy._plan_disjoint(x.vt.tr, x.asker.q, np.arange(len(x.asker.q)), e, self.joint_K)
                e = e.copy()
                e[sel] += 1e6
            self.cache[x.vid] = e
        return self.cache[x.vid][x.cand]


def make_variant(name, cp, loaded, seed):
    """-> (keyword arguments of cpolicy.run_batch, per-video list arguments)."""
    cfg, model, am, chain, w, pri = loaded
    r = cpolicy._chain_switch_rate(chain)
    halt = {"order": "frame_eig_chain", "plan": "wave"}
    if name == "halt":
        return halt, None
    if name == "halt_callable":
        return {"plan": "wave", "order": lambda x: cpolicy._frame_eig_chain(
            x.asker.po_s[x.cand], x.vt.tr, x.nodes, x.p, x.pG, x.mm, r, count="chain")}, None
    if name == "node_eig":
        return {"order": "eig", "plan": None}, None
    if name.startswith("uniform"):
        K = int(name.split("_")[0][len("uniform"):])
        allowed = {v: uniform_nodes(cp.store.T[v], K, name.endswith("_fill")) for v in cp.vids}
        # the set is fixed in advance; the order in which its nodes are asked does not change the final posterior
        return {"order": "frame_eig_chain", "plan": None}, {"allowed": allowed}
    if name.startswith("random_r"):
        rng = np.random.default_rng([20261212, int(name[len("random_r"):]), int(seed)])   # one stream per draw and seed
        return {"plan": "wave", "order": lambda x: rng.random(len(x.cand))}, None
    if name == "oneshot":
        return {"plan": "wave", "order": OneShot(r)}, None
    if name.startswith("oneshot_joint"):
        return {"plan": "wave", "order": OneShot(r, int(name[len("oneshot_joint"):]))}, None
    if name == "nowave":
        return {"order": "frame_eig_chain", "plan": None}, None
    if name == "disjoint_only":
        return {"order": "frame_eig_chain", "plan": None, "no_nested": True}, None
    if name.startswith("temper_"):
        alpha = float(name.split("_")[1])    # tempered posterior; the question score still uses the untempered
        # predictive distribution of the candidates' answers (the hook rewrites the stored rows only)
        return dict(halt, ll_weight=lambda a, b, wave, T: np.full(len(a), alpha), ll_weight_scope="all"), None
    if name.startswith("count_"):
        cnt = name.split("_")[1]
        return {"plan": "wave", "order": lambda x: cpolicy._frame_eig_chain(
            x.asker.po_s[x.cand], x.vt.tr, x.nodes, x.p, x.pG, x.mm, r, count=cnt)}, None
    if name == "c1":
        return dict(halt, prior_weight=(w[0], w[1], 1.0)), None
    if name == "noweight":
        return dict(halt, prior_weight=None), None
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    for v in a.variants:
        assert v in SPEC, v
    torch.set_num_threads(a.threads)
    od = C.OUT / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"run_{a.corpus}_{a.tag}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, a.variants,
          flush=True)
    cp = C.Corpus(a.corpus)
    for seed, (trial, stored) in C.o_trials(a.corpus).items():
        name = f"seed{seed}_{trial.name}"
        todo = [v for v in a.variants if not (od / f"{name}__{v}.json").exists()]
        if not todo:
            continue
        loaded = cp.load(trial, a.device)
        cfg, model, am, chain, w, pri = loaded
        for var in todo:
            t0 = time.time()
            max_calls, budgets = SPEC[var]
            kw, per_video = make_variant(var, cp, loaded, seed)
            runs = C.run_policy(cp, loaded, cp.vids, max_calls, a.device, per_video=per_video, **kw)
            res = {"trial": str(trial.relative_to(C.ROOT)), "seed": seed, "tag": f"O{seed}", "corpus": a.corpus,
                   "variant": var, "split": "test", "host": socket.gethostname(),
                   "created": datetime.now().astimezone().isoformat(), "prior_weight_abc": list(w),
                   "switch_rate": cpolicy._chain_switch_rate(chain), "stored_halt_test_at_8": stored,
                   "seconds": None, "budgets": {}}
            for B in budgets:
                res["budgets"][C.budget_key(B)] = C.evaluate(cp, runs, cp.vids, B)
            res["seconds"] = time.time() - t0
            asked = {}
            for v in cp.vids:
                tr = qtree.tree(cp.store.T[v])
                asked[v] = [[int(tr["a"][n]), int(tr["b"][n])] for n in runs[v]["asked"][:16]]
            (od / f"{name}__{var}.asked.json").write_text(json.dumps(asked) + "\n")
            (od / f"{name}__{var}.json").write_text(json.dumps(res, indent=1) + "\n")
            print(f"{a.corpus} {name} {var} {time.time() - t0:.0f}s | " + " | ".join(
                f"K={k} AP {r['pooled_ap']:.4f} ROC {r['pooled_roc']:.4f} W {r['within_roc']:.4f} calls "
                f"{r['mean_calls']:.2f}" for k, r in res["budgets"].items()), flush=True)
            del runs
    print("DONE", a.corpus, a.tag, flush=True)


if __name__ == "__main__":
    main()
