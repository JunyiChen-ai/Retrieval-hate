"""Per-video question mode (experiments/20261130_per_video_depth/README.md section 4).

Revision 7 asks the 2^d equal windows of tree depth d first and then continues with the greedy EIG policy, with one d
per corpus and budget chosen on the validation labels. Here the first level is decided for every video on its own,
without labels: with B calls and D = floor(log2 B),

  n* = the queryable node with the largest expected information gain before any answer (the first question of the
       greedy policy under the video's weighted prior, the tree and the answer model);
  tree mode   when n* is a leaf of the question tree (shorter than 2 F_FRAMES seconds: its halves cannot both be
              asked) and lies below the level the budget can sweep (depth of n* > D): first level 0, the greedy EIG
              policy;
  sweep mode  otherwise: first level D (the 2^D equal windows first, in EIG order; qtree.depth_nodes falls back on
              short videos as in revision 7), then the greedy policy.

With D = 0 (one call) both modes are the greedy policy. Nothing is fitted and no constant is added: F_FRAMES is the
tree's existing shortest question.
"""
from __future__ import annotations

import numpy as np
import torch

from . import cpolicy, qtree


def first_level(T, first_node, budget):
    """First level (0 = tree mode, else D) of a video of T seconds whose greedy first question is node `first_node`
    (node id in qtree.tree(T); None when the video has no queryable node) under a budget of `budget` calls."""
    D = int(np.floor(np.log2(budget))) if budget >= 1 else 0
    if first_node is None or D == 0:
        return 0
    tr = qtree.tree(T)
    n = int(first_node)
    leaf = int(tr["b"][n] - tr["a"][n]) < 2 * qtree.F_FRAMES
    return 0 if (leaf and int(tr["depth"][n]) > D) else D


def first_questions(model, store, vids, am, chain, answers, cfg, device, prior_weight=None):
    """{video: node id of the greedy policy's first question, or None}. The node is the one cpolicy.run_batch picks at
    its first step, i.e. before any answer is read (the one-call run below looks its answer up afterwards; that
    answer is not used here)."""
    out = {}
    order = sorted(vids, key=lambda v: store.T[v])
    for i in range(0, len(order), int(cfg["eval_chunk"])):
        chunk = order[i:i + int(cfg["eval_chunk"])]
        with torch.no_grad():
            runs = cpolicy.run_batch(model, store, chunk, am, chain, answers, cfg["categories"], 1, device,
                                     order="eig", prior_weight=prior_weight)
        for v in chunk:
            out[v] = int(runs[v]["asked"][0]) if runs[v]["asked"] else None
    return out


def run(model, store, vids, am, chain, answers, cfg, budget, device, prior_weight=None, first_nodes=None):
    """The per-video policy with `budget` calls. Returns (runs as cpolicy.run_batch, {video: first level}).
    first_nodes: the result of first_questions for these videos (computed here when None)."""
    if first_nodes is None:
        first_nodes = first_questions(model, store, vids, am, chain, answers, cfg, device, prior_weight)
    level = {v: first_level(store.T[v], first_nodes[v], budget) for v in vids}
    runs = {}
    order = sorted(vids, key=lambda v: store.T[v])
    for i in range(0, len(order), int(cfg["eval_chunk"])):
        chunk = order[i:i + int(cfg["eval_chunk"])]
        first = [set(qtree.depth_nodes(store.T[v], level[v]).tolist()) if level[v] else set() for v in chunk]
        with torch.no_grad():
            runs.update(cpolicy.run_batch(model, store, chunk, am, chain, answers, cfg["categories"], budget, device,
                                          order="eig", prior_weight=prior_weight, first=first))
    return runs, level
