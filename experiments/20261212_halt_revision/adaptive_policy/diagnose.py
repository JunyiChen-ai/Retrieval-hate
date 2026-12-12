"""Phase 1 diagnosis (README.md section 2) on the O checkpoints, test split, K = 8 (labels used to measure only).

    python experiments/20261212_halt_revision/adaptive_policy/diagnose.py --corpus hatemm

A  which nodes HALT / One-shot / Uniform ask (length, depth, coverage, repeat coverage, nesting)
B  results by video length and by hateful fraction (per-video AUC of hateful videos; pooled metrics by length)
C  HALT against One-shot: how often the choices differ, and the metrics on the videos where they differ
D  how informative the answers are: label-based (answer level against the node's true state, by node length) and
   model-based (movement of P(G = 1) and of the within-video posterior per answer; distance between the answer
   model's state tables)
E  what HALT's score rewards: share of the chosen node's score that comes from the outside (video-state) term
Output: runs/20261212_halt_revision/adaptive_policy/diag/<corpus>.json (per seed and 3-seed mean). Per-video AUC here
uses the evaluator's rank formula (hc.fec.rank_roc_auc); group means are diagnostic, not evaluator output."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket

import numpy as np
import torch

import ap_common as A
from ap_common import C, qtree
import policies as P

hc = C.hc
K = 8
BUCKETS = ((4, 8), (8, 16), (16, 32), (32, 64), (64, 10 ** 9))


def logit(x):
    x = np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(x) - np.log1p(-x)


def cover_stats(T, tr, asked):
    a, b = tr["a"][asked], tr["b"][asked]
    L = (b - a).astype(np.float64)
    cov = np.zeros(T)
    fin = np.full(T, float(T))
    for x, y in zip(a, b):
        cov[x:y] += 1
        fin[x:y] = np.minimum(fin[x:y], y - x)
    nested = [(((a <= a[i]) & (b[i] <= b)) | ((a[i] <= a) & (b <= b[i]))).sum() > 1 for i in range(len(a))]
    cuts = set(a.tolist()) | set(b.tolist()) | {0, T}
    return {"n": len(a), "len": L.mean(), "rel_len": (L / T).mean(), "depth": tr["depth"][asked].mean(),
            "coverage": (cov > 0).mean(), "cover_count": cov.mean(), "cover_count_covered": cov[cov > 0].mean(),
            "nested_share": float(np.mean(nested)), "finest_rel": (fin / T).mean(), "cells": len(cuts) - 1,
            "root": float(((a == 0) & (b == T)).any()), "min_len": L.min(), "max_len": L.max()}


def mean_dict(ds):
    return {k: float(np.mean([d[k] for d in ds])) for k in ds[0]} if ds else {}


def auc_of(cp, runs, v, k):
    sv = runs[v]["scores"]
    return hc.fec.rank_roc_auc(np.round(np.asarray(sv[min(k, len(sv) - 1)], dtype=np.float64), 6),
                               np.asarray(cp.gt[v]))


def terciles(vals):
    q = np.quantile(vals, [1 / 3, 2 / 3])
    return np.searchsorted(q, vals, side="right"), [float(x) for x in q]


def part_d1(cp):
    """Label-based answer informativeness, independent of the checkpoint. level = the cached answer's level (0..7,
    quantile bin of p_yes). z = the node contains at least one hateful second."""
    rows = []                                    # video index, label, L, level, z, hateful share of the node
    for i, v in enumerate(cp.vids):
        y = np.asarray(cp.gt[v], dtype=np.float64)
        cy = np.concatenate([[0.0], np.cumsum(y)])
        T = cp.store.T[v]
        for (a, b), o in cp.answers[v].items():
            if o is None or b - a < qtree.F_FRAMES or b > T:
                continue
            h = cy[b] - cy[a]
            rows.append((i, cp.labels[v], b - a, int(np.asarray(o)[0]), float(h > 0), h / (b - a), (b - a) / T))
    R = np.asarray(rows, dtype=np.float64)
    out = {"n_nodes": int(len(R)), "by_length": {}}
    root = R[R[:, 6] == 1.0]
    out["root_level_video_auc"] = hc.fec.rank_roc_auc(root[:, 3], root[:, 1])
    vm = np.asarray([R[R[:, 0] == i][:, 3].mean() for i in np.unique(R[:, 0])])
    vl = np.asarray([R[R[:, 0] == i][0, 1] for i in np.unique(R[:, 0])])
    out["mean_level_video_auc"] = hc.fec.rank_roc_auc(vm, vl)
    for lo, hi in BUCKETS:
        Bk = R[(R[:, 2] >= lo) & (R[:, 2] < hi)]
        if len(Bk) < 20:
            continue
        pos = Bk[Bk[:, 1] == 1]
        d = {"n": int(len(Bk)), "n_pos_video_nodes": int(len(pos)),
             "share_z1_in_pos_videos": float(pos[:, 4].mean()) if len(pos) else None,
             "mean_level_neg_video": float(Bk[Bk[:, 1] == 0][:, 3].mean()) if (Bk[:, 1] == 0).any() else None,
             "mean_level_pos_z0": float(pos[pos[:, 4] == 0][:, 3].mean()) if (pos[:, 4] == 0).any() else None,
             "mean_level_pos_z1": float(pos[pos[:, 4] == 1][:, 3].mean()) if (pos[:, 4] == 1).any() else None,
             "auc_level_for_video_label": hc.fec.rank_roc_auc(Bk[:, 3], Bk[:, 1]),
             "auc_level_for_z_pooled_pos_videos": hc.fec.rank_roc_auc(pos[:, 3], pos[:, 4]) if len(pos) else None}
        w, sp = [], []
        for i in np.unique(pos[:, 0]):
            g = pos[pos[:, 0] == i]
            x = hc.fec.rank_roc_auc(g[:, 3], g[:, 4])
            if x is not None:
                w.append(x)
            if len(g) >= 4 and np.ptp(g[:, 3]) > 0 and np.ptp(g[:, 5]) > 0:
                from scipy.stats import spearmanr
                sp.append(float(spearmanr(g[:, 3], g[:, 5])[0]))
        d["auc_level_for_z_within_video"] = float(np.mean(w)) if w else None
        d["n_videos_within"] = len(w)
        d["spearman_level_hate_share_within_video"] = float(np.mean(sp)) if sp else None
        # share of the level variance that lies between videos (answers of one video moving together)
        ids = Bk[:, 0]
        gm = Bk[:, 3].mean()
        between = sum(len(Bk[ids == i]) * (Bk[ids == i][:, 3].mean() - gm) ** 2 for i in np.unique(ids))
        d["between_video_variance_share"] = float(between / max(((Bk[:, 3] - gm) ** 2).sum(), 1e-12))
        if len(pos):
            ids, gm = pos[:, 0], pos[:, 3].mean()
            between = sum(len(pos[ids == i]) * (pos[ids == i][:, 3].mean() - gm) ** 2 for i in np.unique(ids))
            d["between_video_variance_share_pos_videos"] = float(between / max(((pos[:, 3] - gm) ** 2).sum(), 1e-12))
        out["by_length"][f"{lo}-{hi if hi < 10 ** 9 else 'inf'}"] = d
    return out


def one_seed(cp, seed, trial):
    ctx = P.Ctx(cp, cp.load(trial, "cpu"), seed, trial)
    runs = {}
    for name in ("halt_rec", "oneshot"):
        spec = P.REG[name][2](ctx, 16)
        runs[name] = C.run_policy(cp, ctx.loaded, cp.vids, 16, "cpu", **spec["kw"])
    spec = P.REG["uniform"][2](ctx, K)
    runs["uniform"] = C.run_policy(cp, ctx.loaded, cp.vids, K, "cpu", per_video=spec["per_video"], **spec["kw"])
    runs["halt"] = runs.pop("halt_rec")
    res = {"trial": str(trial.relative_to(C.ROOT)), "metrics": {}, "A": {}, "B": {}, "C": {}, "D2": {}, "E": {}}
    pos = [v for v in cp.vids if v in cp.hate]
    neg = [v for v in cp.vids if v not in cp.hate]
    for name, rn in runs.items():
        res["metrics"][name] = A.strip(C.evaluate(cp, rn, cp.vids, K))
    res["metrics"]["prior"] = A.strip(C.evaluate(cp, runs["halt"], cp.vids, 0))
    # ---- A
    for name, rn in runs.items():
        st = {v: cover_stats(cp.store.T[v], qtree.tree(cp.store.T[v]), np.asarray(rn[v]["asked"][:K], dtype=np.int64))
              for v in cp.vids if len(rn[v]["asked"]) > 0}
        res["A"][name] = {"all": mean_dict([st[v] for v in cp.vids if v in st]),
                          "hateful": mean_dict([st[v] for v in pos if v in st]),
                          "non_hateful": mean_dict([st[v] for v in neg if v in st])}
    # ---- B
    auc = {name: {v: auc_of(cp, rn, v, K) for v in pos} for name, rn in runs.items()}
    auc["prior"] = {v: auc_of(cp, runs["halt"], v, 0) for v in pos}
    ok = [v for v in pos if auc["halt"][v] is not None]
    Tv = np.asarray([cp.store.T[v] for v in ok], dtype=np.float64)
    fr = np.asarray([float(np.mean(cp.gt[v])) for v in ok])
    for key, vals in (("by_length", Tv), ("by_hateful_fraction", fr)):
        g, q = terciles(vals)
        res["B"][key] = {"cuts": q, "groups": []}
        for k in range(3):
            sel = [v for v, gi in zip(ok, g) if gi == k]
            res["B"][key]["groups"].append({"n": len(sel), "mean_value": float(vals[g == k].mean()) if sel else None,
                                            **{name: float(np.mean([auc[name][v] for v in sel])) if sel else None
                                               for name in auc}})
    res["B"]["n_auc_videos"] = len(ok)
    res["B"]["wins"] = {f"{x}>{y}": float(np.mean([auc[x][v] > auc[y][v] for v in ok]))
                        for x, y in (("halt", "uniform"), ("uniform", "halt"), ("halt", "oneshot"),
                                     ("oneshot", "halt"))}
    Ta = np.asarray([cp.store.T[v] for v in cp.vids], dtype=np.float64)
    g, q = terciles(Ta)
    res["B"]["pooled_by_length"] = {"cuts": q, "groups": []}
    for k in range(3):
        sel = [v for v, gi in zip(cp.vids, g) if gi == k]
        row = {"n": len(sel), "n_hateful": len([v for v in sel if v in cp.hate])}
        for name, rn in runs.items():
            m = C.evaluate(cp, rn, sel, K)
            row[name] = {k2: m[k2] for k2 in C.METS + ("mean_calls",)}
        res["B"]["pooled_by_length"]["groups"].append(row)
    # ---- C
    for other in ("oneshot", "uniform"):
        diff_step = np.zeros(K)
        n_step = np.zeros(K)
        over, same, differ = [], [], []
        for v in cp.vids:
            h, o = runs["halt"][v]["asked"][:K], runs[other][v]["asked"][:K]
            if not h:
                continue
            for j in range(min(len(h), len(o))):
                n_step[j] += 1
                diff_step[j] += h[j] != o[j]
            ov = len(set(h) & set(o)) / len(h)
            over.append(ov)
            (same if set(h) == set(o) else differ).append(v)
        d = {"differ_share_by_step": [float(x) for x in diff_step / np.maximum(n_step, 1)],
             "mean_set_overlap": float(np.mean(over)), "n_same_set": len(same), "n_different_set": len(differ)}
        if other == "oneshot" and any(v in cp.hate for v in differ) and any(v not in cp.hate for v in differ):
            for name in ("halt", other):
                m = C.evaluate(cp, runs[name], differ, K)
                d[f"different_set_{name}"] = {k2: m[k2] for k2 in C.METS}
            both = [v for v in differ if v in cp.hate and auc["halt"][v] is not None]
            d["different_set_n_auc_videos"] = len(both)
            if both:
                dd = np.asarray([auc["halt"][v] - auc[other][v] for v in both])
                d["different_set_auc_delta_mean"] = float(dd.mean())
                d["different_set_auc_halt_better_share"] = float((dd > 0).mean())
                d["different_set_auc_other_better_share"] = float((dd < 0).mean())
            # video-level: change of |P(G) - label| on the differing videos
            e = np.asarray([abs(runs["halt"][v]["p_G"][min(K, len(runs["halt"][v]["p_G"]) - 1)] - cp.labels[v])
                            - abs(runs[other][v]["p_G"][min(K, len(runs[other][v]["p_G"]) - 1)] - cp.labels[v])
                            for v in differ])
            d["different_set_pG_error_delta_mean"] = float(e.mean())
            d["different_set_pG_halt_better_share"] = float((e < 0).mean())
        res["C"][other] = d
    # ---- D2 (model-based, HALT's trajectory)
    dG, dr_in, dr_out = [[] for _ in range(K)], [[] for _ in range(K)], [[] for _ in range(K)]
    for v in cp.vids:
        rn = runs["halt"][v]
        tr = qtree.tree(cp.store.T[v])
        for j, n in enumerate(rn["asked"][:K]):
            g0, g1 = rn["p_G"][j], rn["p_G"][j + 1]
            dG[j].append(abs(logit(g1) - logit(g0)))
            r0 = logit(np.asarray(rn["scores"][j]) / max(g0, 1e-12))
            r1 = logit(np.asarray(rn["scores"][j + 1]) / max(g1, 1e-12))
            a, b = int(tr["a"][n]), int(tr["b"][n])
            m = np.zeros(len(r0), dtype=bool)
            m[a:b] = True
            dr_in[j].append(float(np.abs(r1 - r0)[m].mean()))
            if (~m).any():
                dr_out[j].append(float(np.abs(r1 - r0)[~m].mean()))
    res["D2"] = {"abs_dlogit_pG_by_step": [float(np.mean(x)) if x else None for x in dG],
                 "abs_dlogit_r_inside_by_step": [float(np.mean(x)) if x else None for x in dr_in],
                 "abs_dlogit_r_outside_by_step": [float(np.mean(x)) if x else None for x in dr_out]}
    am = ctx.loaded[2]
    with torch.no_grad():
        lp = am.level_logp(torch.as_tensor([4.0, 8.0, 16.0, 32.0, 64.0, 128.0])).double().numpy()[:, 0]   # len, S, lev
    pp = np.exp(lp)
    res["D2"]["answer_model_n_state"] = int(pp.shape[1])
    if pp.shape[1] == 2:                         # two-state table: a hate-free node answers as in a non-hateful video
        pp = pp[:, [0, 0, 1]]
    res["D2"]["answer_model"] = {
        "lengths": [4, 8, 16, 32, 64, 128],
        "tv_s0_s2": [float(0.5 * np.abs(x[0] - x[2]).sum()) for x in pp],
        "tv_s0_s1": [float(0.5 * np.abs(x[0] - x[1]).sum()) for x in pp],
        "tv_s1_s2": [float(0.5 * np.abs(x[1] - x[2]).sum()) for x in pp],
        "mean_level": [[float((x[s] * np.arange(x.shape[1])).sum()) for s in range(3)] for x in pp]}
    res["D2"]["prior_weight_abc"] = list(ctx.loaded[4])
    res["D2"]["switch_rate"] = ctx.r
    # ---- E
    rec = np.asarray([r[1:] for r in ctx.rec], dtype=np.float64)
    col = {c: i for i, c in enumerate(P.REC_COLS)}
    rec = rec[rec[:, col["step"]] < K]
    den = rec[:, col["halt_in"]] + rec[:, col["halt_out"]]
    share = np.where(den > 1e-9, rec[:, col["halt_out"]] / np.where(den > 1e-9, den, 1.0), np.nan)
    rel = rec[:, col["L"]] / rec[:, col["T"]]
    E = {"by_step": [], "by_pG": []}
    for j in range(K):
        s = rec[:, col["step"]] == j
        E["by_step"].append({"step": j, "n": int(s.sum()), "outside_share": float(np.nanmean(share[s])),
                             "rel_len": float(rel[s].mean()), "pG": float(rec[s][:, col["pG"]].mean()),
                             "I_G": float(rec[s][:, col["I_G"]].mean()), "I_z": float(rec[s][:, col["I_z"]].mean())})
    for lo, hi in ((0, .2), (.2, .5), (.5, .8), (.8, 1.01)):
        s = (rec[:, col["pG"]] >= lo) & (rec[:, col["pG"]] < hi)
        if s.any():
            E["by_pG"].append({"pG": [lo, hi], "n": int(s.sum()), "outside_share": float(np.nanmean(share[s])),
                               "rel_len": float(rel[s].mean()), "I_G": float(rec[s][:, col["I_G"]].mean()),
                               "I_z": float(rec[s][:, col["I_z"]].mean())})
    E["outside_share_all"] = float(np.nanmean(share))
    res["E"] = E
    return res


def avg(xs):
    """Mean over seeds of nested dict / list structures of numbers (None and strings from the first seed)."""
    x = xs[0]
    if isinstance(x, dict):
        return {k: avg([y[k] for y in xs if k in y]) for k in x}
    if isinstance(x, list):
        if all(isinstance(y, list) and len(y) == len(x) for y in xs):
            return [avg([y[i] for y in xs]) for i in range(len(x))]
        return x
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        v = [y for y in xs if isinstance(y, (int, float))]
        return float(np.mean(v))
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--tag", default="diag")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    od = A.OUT / "diag"
    od.mkdir(parents=True, exist_ok=True)
    (A.OUT / f"run_{a.tag}_{a.corpus}_{'-'.join(map(str, a.seeds))}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, flush=True)
    cp = C.Corpus(a.corpus)
    out = {"corpus": a.corpus, "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
           "n_videos": len(cp.vids), "n_hateful": len(cp.hate), "K": K, "seeds": {}}
    Tall = np.asarray([cp.store.T[v] for v in cp.vids])
    out["video_length"] = {"mean": float(Tall.mean()), "median": float(np.median(Tall)),
                           "q10": float(np.quantile(Tall, .1)), "q90": float(np.quantile(Tall, .9))}
    fr = np.asarray([float(np.mean(cp.gt[v])) for v in cp.vids if v in cp.hate])
    out["hateful_fraction_in_hateful_videos"] = {"mean": float(fr.mean()), "median": float(np.median(fr)),
                                                 "share_all_hateful": float((fr == 1).mean())}
    out["D1"] = part_d1(cp)
    print("D1 done", flush=True)
    ts = A.trial_sets(a.corpus)
    for s in a.seeds:
        out["seeds"][str(s)] = one_seed(cp, s, ts["O"][s])
        m = out["seeds"][str(s)]["metrics"]
        print(a.corpus, s, {k: [round(m[k][x], 4) for x in C.METS] for k in m}, flush=True)
    out["mean"] = avg(list(out["seeds"].values()))
    (od / f"{a.corpus}{'' if len(a.seeds) == 3 else '_' + '-'.join(map(str, a.seeds))}.json").write_text(
        json.dumps(out, indent=1) + "\n")
    print("DONE", a.corpus, a.tag, flush=True)


if __name__ == "__main__":
    main()
