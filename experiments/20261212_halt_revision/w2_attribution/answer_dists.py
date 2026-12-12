"""W2 attribution, experiment C (README.md): distributions of the cached VLM answers (soft P(Yes) of source
soft_both and its 8-level quantisation, the answers HALT reads) by true node state, per corpus, split and node-length
bin, and what the checkpoints' answer tables assume for each state. CPU, no policy run, no VLM call.

States (per-second labels, validation and test only; diagnosis): 0 = node of a non-hateful video, 1 = node of a
hateful video with no hateful second, 2 = node with at least one hateful second. The training split has no per-second
labels in the frozen ground truth: there state 0 = node of a non-hateful video, "pos_root" = root of a hateful video
(state 2 by definition), "pos_other" = any other node of a hateful video (state 1 or 2, unknown).

Separation numbers are sklearn ROC-AUCs between two groups of NODES (how well the raw P(Yes) tells the states apart);
they are descriptive statistics of the answers, not localisation metrics of a method.

Output: runs/20261212_halt_revision/w2_attribution/answer_dists/<corpus>.json"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import common as C
from qtl import cpolicy, data as qdata, policy, qtree                 # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_trial                                 # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

L = 8
DIST_BINS = ("<8 s", "8-31 s", ">=32 s")


def jsd(h1, h2):
    """Jensen-Shannon divergence in bits between two level histograms (counts)."""
    p, q = h1 / max(h1.sum(), 1), h2 / max(h2.sum(), 1)
    m = 0.5 * (p + q)

    def kl(x, y):
        k = x > 0
        return float((x[k] * np.log2(x[k] / y[k])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def auc(lo, hi):
    """P(value of the `hi` group > value of the `lo` group), ties half."""
    if len(lo) < 5 or len(hi) < 5:
        return None
    return float(roc_auc_score(np.r_[np.zeros(len(lo)), np.ones(len(hi))], np.r_[lo, hi]))


def icc(values, groups):
    """One-way random-effects intraclass correlation of `values` over `groups` (videos): share of the variance that is
    between videos. ANOVA estimator with the unbalanced-design n0."""
    ug, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    if len(ug) < 2 or len(values) <= len(ug):
        return None
    gm = np.bincount(inv, weights=values) / cnt
    grand = values.mean()
    msb = float((cnt * (gm - grand) ** 2).sum() / (len(ug) - 1))
    msw = float(((values - gm[inv]) ** 2).sum() / (len(values) - len(ug)))
    n0 = (len(values) - (cnt ** 2).sum() / len(values)) / (len(ug) - 1)
    den = msb + (n0 - 1) * msw
    return None if den <= 0 else float((msb - msw) / den)


def video_means(x, vid):
    cnt = np.bincount(vid)
    return (np.bincount(vid, weights=x)[cnt > 0]) / cnt[cnt > 0]


def group_stats(p, lv):
    return {"n": int(len(p)), "mean_p": float(p.mean()) if len(p) else None,
            "mean_level": float(lv.mean()) if len(lv) else None,
            "hist": np.bincount(lv, minlength=L).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    od = C.OUT / "answer_dists"
    od.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"run_answer_dists_{a.corpus}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, flush=True)

    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    qdata.configure_source("soft_both", 8)
    answers, T_ans = qdata.load_answers(a.corpus, "soft_both")
    P, _, _ = qdata.load_soft_p(a.corpus, "soft_both")
    edges = qdata.SOFT_EDGES[(a.corpus, "soft_both")]
    res = {"corpus": a.corpus, "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
           "level_edges_p_yes": [float(x) for x in edges], "len_bins": C.LEN_BINS, "splits": {}, "tables": {}}

    # ---- node records per split
    rec = {}
    for sp in ("train", "val", "test"):
        rows = {k: [] for k in ("vid", "a", "b", "p", "level", "state", "frac", "lbin", "dist", "root")}
        for i, v in enumerate(ids[sp]):
            if v not in answers:
                continue
            T = T_ans[v]
            g = np.asarray(gt[sp][v]) if sp != "train" else None
            pos_t = np.flatnonzero(g) if g is not None else np.zeros(0, dtype=np.int64)
            for (x, y) in sorted(answers[v]):
                o = answers[v][(x, y)]
                if o is None or y - x < qtree.F_FRAMES or (x, y) not in qtree.tree(T)["index"]:
                    continue
                root = int(x == 0 and y == T)
                if sp == "train":                                      # no per-second labels
                    s, f, d = (0 if labels[v] == 0 else (3 if root else 4)), -1.0, -1.0
                else:
                    s, f = C.node_state(labels[v], g, x, y)
                    d = -1.0
                    if s == 1 and len(pos_t):                         # seconds between the node and the nearest hateful second
                        d = float(np.minimum(np.abs(pos_t - x), np.abs(pos_t - (y - 1))).min())
                for k, val in (("vid", i), ("a", x), ("b", y), ("p", P[v][(x, y)]), ("level", int(o[0])), ("state", s),
                               ("frac", f), ("lbin", C.len_bin(y - x)), ("dist", d), ("root", root)):
                    rows[k].append(val)
        rec[sp] = {k: np.asarray(x, dtype=np.float64 if k in ("p", "frac", "dist") else np.int64)
                   for k, x in rows.items()}

    for sp, r in rec.items():
        out = {"n_videos": int(len(np.unique(r["vid"]))), "by_len": {}}
        for bi, bname in list(enumerate(C.LEN_BINS)) + [(-1, "all")]:
            mb = np.ones(len(r["a"]), dtype=bool) if bi < 0 else r["lbin"] == bi
            e = {}
            names = {0: "state0", 1: "state1", 2: "state2", 3: "pos_root", 4: "pos_other"}
            for s, nm in names.items():
                k = mb & (r["state"] == s)
                if k.any():
                    e[nm] = group_stats(r["p"][k], r["level"][k])
                    e[nm]["n_videos"] = int(len(np.unique(r["vid"][k])))
            pairs = (("state0", "state1", 0, 1), ("state1", "state2", 1, 2), ("state0", "state2", 0, 2),
                     ("state0", "pos_root", 0, 3), ("state0", "pos_other", 0, 4))
            for n1, n2, s1, s2 in pairs:
                k1, k2 = mb & (r["state"] == s1), mb & (r["state"] == s2)
                if k1.sum() < 5 or k2.sum() < 5:
                    continue
                d = {"jsd_bits_levels": jsd(np.bincount(r["level"][k1], minlength=L).astype(float),
                                            np.bincount(r["level"][k2], minlength=L).astype(float)),
                     "auc_p": auc(r["p"][k1], r["p"][k2]), "auc_level": auc(r["level"][k1], r["level"][k2])}
                # one value per video (its mean P(Yes) over the group's nodes): removes the within-video dependence
                d["auc_p_video_means"] = auc(video_means(r["p"][k1], r["vid"][k1]), video_means(r["p"][k2], r["vid"][k2]))
                e[f"{n1}_vs_{n2}"] = d
            if sp != "train":
                k2 = mb & (r["state"] == 2)
                e["state2_by_hateful_fraction"] = {
                    fb: group_stats(r["p"][k2 & (np.minimum(np.ceil(r["frac"] * 4) - 1, 3) == fi)],
                                    r["level"][k2 & (np.minimum(np.ceil(r["frac"] * 4) - 1, 3) == fi)])
                    for fi, fb in enumerate(C.FRAC_BINS)}
                if k2.sum() > 10:
                    rho = spearmanr(r["frac"][k2], r["p"][k2])
                    e["state2_spearman_fraction_p"] = None if np.isnan(rho[0]) else float(rho[0])
                k1 = mb & (r["state"] == 1) & (r["dist"] >= 0)
                db = np.where(r["dist"] < 8, 0, np.where(r["dist"] < 32, 1, 2))
                e["state1_by_distance_to_hate"] = {dn: group_stats(r["p"][k1 & (db == di)], r["level"][k1 & (db == di)])
                                                   for di, dn in enumerate(DIST_BINS)}
            out["by_len"][bname] = e
        # share of the level variance between videos, per state, after removing the length-bin mean
        out["icc_level_within_video"] = {}
        for s, nm in ((0, "state0"), (1, "state1"), (2, "state2"), (4, "pos_other")):
            k = r["state"] == s
            if k.sum() < 10:
                continue
            x = r["level"][k].astype(np.float64)
            lb = r["lbin"][k]
            for b in np.unique(lb):
                x[lb == b] -= x[lb == b].mean()
            out["icc_level_within_video"][nm] = icc(x, r["vid"][k])
        res["splits"][sp] = out

    # ---- what the checkpoints' answer tables assume (O and V trials)
    lev = np.arange(L, dtype=np.float64)
    for trial_s, tags in sorted(C.select_trials(a.corpus).items()):
        trial = C.trial_path(trial_s)
        _, cfg, _, am, _ = load_trial(trial, a.device, answers, ids, model_factory=make_model)
        t = {"tags": tags, "n_state": int(cfg["n_state"]), "splits": {}}
        cache = {}

        def table(T):
            if T not in cache:
                cache[T] = policy.Asker(cpolicy._vt(T), am, cfg["categories"])
            return cache[T]
        for sp in ("val", "test"):
            r = rec[sp]
            vids = ids[sp]
            po = np.zeros((len(r["a"]), 3, L))
            for j in range(len(r["a"])):
                ak = table(T_ans[vids[int(r["vid"][j])]])
                po[j] = ak.po_s[ak.qpos[int(ak.vt.tr["index"][(int(r["a"][j]), int(r["b"][j]))])]]
            lp = np.log(np.clip(po, 1e-300, None))
            obs = r["level"]
            ll = lp[np.arange(len(obs)), :, obs]                      # n, 3: log P(observed level | table state)
            o = {}
            for bi, bname in list(enumerate(C.LEN_BINS)) + [(-1, "all")]:
                mb = np.ones(len(obs), dtype=bool) if bi < 0 else r["lbin"] == bi
                e = {}
                for s in (0, 1, 2):
                    k = mb & (r["state"] == s)
                    if k.sum() < 5:
                        continue
                    emp = np.bincount(obs[k], minlength=L) / k.sum()
                    mod = po[k, s].mean(0)                            # the table's level distribution for these nodes
                    nz = emp > 0
                    e[f"state{s}"] = {
                        "n": int(k.sum()), "mean_level_data": float(obs[k].mean()), "mean_level_table": float(mod @ lev),
                        "hist_table": mod.tolist(),
                        "kl_bits_data_to_table": float((emp[nz] * np.log2(emp[nz] / mod[nz])).sum()),
                        # evidence per answer for "hateful node" against "clean node": log P(o | 2) - log P(o | 1)
                        "mean_llr_2_vs_1_nats": float((ll[k, 2] - ll[k, 1]).mean()),
                        # evidence per answer for "hateful video" against "normal video" if the node were hateful
                        "mean_llr_2_vs_0_nats": float((ll[k, 2] - ll[k, 0]).mean()),
                        "share_llr_2_vs_1_positive": float(((ll[k, 2] - ll[k, 1]) > 0).mean())}
                # separation the table expects between a hateful node and a clean node of this length mix
                k2, k1 = mb & (r["state"] == 2), mb & (r["state"] == 1)
                if k2.sum() >= 5:
                    h2, h0 = po[k2, 2].mean(0), po[k2, 0].mean(0)
                    c0 = np.cumsum(h0) - h0
                    e["table_auc_hate_vs_nohate"] = float((h2 * (c0 + 0.5 * h0)).sum())
                o[bname] = e
            t["splits"][sp] = o
        res["tables"][f"seed{trial.parent.name[4:]}_{trial.name}"] = t
        print(a.corpus, trial.name, tags, "table done", flush=True)
    (od / f"{a.corpus}.json").write_text(json.dumps(res, indent=1) + "\n")
    print("DONE", a.corpus, flush=True)


if __name__ == "__main__":
    main()
