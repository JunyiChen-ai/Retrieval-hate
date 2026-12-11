"""E1: video-level discrimination, positive-only / Oracle-G localization and segment mAP@tIoU for HALT and every
Table 1 baseline (plus the dense fixed-window runs that are not Table 1 rows, as supplementary rows), from the stored
1 fps test scores. Definitions in common.py and README.md. Training-based rows: mean over the 3 seeds (sd, n - 1).
    python experiments/20261212_halt_revision/e1_e5/e1_metrics.py
Output runs/20261212_halt_revision/e1_e5/e1_metrics.json, e1_summary.json.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import socket
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                         # noqa: E402

MAP_VARIANTS = {"primary": dict(nms=0.5, scoring="inner"), "nms0.3": dict(nms=0.3, scoring="inner"),
                "nms0.7": dict(nms=0.7, scoring="inner"), "oic": dict(nms=0.5, scoring="oic")}
REPLAY = C.OUT / "replay"


def halt_pg(corpus, tag):
    """Posterior P(G = 1 | answers, X) after 8 calls (and the prior, 0 calls) of the Table 1 HALT checkpoint of one
    seed, from replay_o.py; None when the replay output is not there."""
    fs = sorted((REPLAY / corpus).glob(f"{tag}_trial*_halt.npz"))
    if len(fs) != 1:
        return None
    z = np.load(fs[0])
    v = [str(x) for x in z["test_vids"]]
    return {"pG_K8": dict(zip(v, z["test_pG_8"].tolist())), "pG_K0": dict(zip(v, z["test_pG0"].tolist()))}


def one(args):
    name, corpus = args
    gt, labels, hate, vids = C.cohort(corpus)
    runs = C.row_runs(name, corpus)
    if not runs:
        return name, corpus, None
    per_seed = {}
    for tag, path, sc in runs:
        r = {"path": path}
        r["official"], _ = C.official(sc, gt, hate)
        r["video"] = {"max": C.video_level({v: float(sc[v].max()) for v in vids}, labels, vids),
                      "topk": C.video_level({v: C.topk_mean(sc[v]) for v in vids}, labels, vids),
                      "mean": C.video_level({v: float(sc[v].mean()) for v in vids}, labels, vids)}
        if name == "HALT (Ours)":
            pg = halt_pg(corpus, tag)
            if pg is not None:
                for k, d in pg.items():
                    r["video"][k] = C.video_level(d, labels, vids)
        r["positive_only"] = C.positive_only(sc, gt, hate, vids)
        neg = min(float(sc[v].min()) for v in vids) < 0
        r["oracle_floor"] = C.oracle_g(sc, gt, labels, vids, "floor") if not neg else None
        if neg:
            # log-odds (dense VLM rows, MARS) or slightly negative smoothed scores (PRISM): Y x score is not an
            # order-preserving operation. Any strictly positive monotone map of the scores (e.g. the sigmoid of a
            # log-odds) followed by the multiplication puts every second of a non-hateful video strictly below
            # every second of a hateful video, i.e. it equals mode "floor" on the scores shifted to be >= 0.
            lo = min(float(sc[v].min()) for v in vids)
            sh = {v: sc[v] - lo for v in vids}
            r["oracle_floor"] = C.oracle_g(sh, gt, labels, vids, "floor")
            r["oracle_multiply"] = dict(r["oracle_floor"])
            r["oracle_note"] = "scores < 0: multiply applied after a strictly positive monotone map (= floor)"
        else:
            r["oracle_multiply"] = C.oracle_g(sc, gt, labels, vids, "multiply")
        r["map"] = {k: C.segment_map(sc, gt, vids, **kw) for k, kw in MAP_VARIANTS.items()}
        per_seed[tag] = r
    return name, corpus, per_seed


def leaves(d, prefix=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from leaves(v, prefix + (k,))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield prefix + (k,), float(v)


def aggregate(per_seed):
    keys = {}
    for tag, r in per_seed.items():
        for k, v in leaves(r):
            keys.setdefault(k, []).append(v)
    mean, sd = {}, {}
    for k, vals in keys.items():
        if len(vals) != len(per_seed):
            continue
        m, s = mean, sd
        for p in k[:-1]:
            m, s = m.setdefault(p, {}), s.setdefault(p, {})
        m[k[-1]] = float(np.mean(vals))
        s[k[-1]] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return mean, sd


def get(d, path):
    for p in path:
        if d is None or p not in d:
            return None
        d = d[p]
    return d


COLS = [("official", "ap"), ("official", "roc"), ("official", "within"),
        ("video", "max", "roc"), ("video", "max", "ap"), ("video", "topk", "roc"), ("video", "topk", "ap"),
        ("positive_only", "ap"), ("positive_only", "roc"), ("oracle_multiply", "ap"), ("oracle_multiply", "roc"),
        ("oracle_floor", "ap"), ("oracle_floor", "roc"),
        ("map", "primary", "0.1"), ("map", "primary", "0.2"), ("map", "primary", "0.3"), ("map", "primary", "0.4"),
        ("map", "primary", "0.5"), ("map", "primary", "avg"), ("map", "nms0.3", "avg"), ("map", "nms0.7", "avg"),
        ("map", "oic", "avg")]


def main():
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "e1_metrics", flush=True)
    names = [r[0] for r in C.TABLE1 + C.SUPP]
    jobs = [(n, c) for n in names for c in C.CORPORA]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one, jobs))
    out = {c: {} for c in C.CORPORA}
    for name, corpus, per_seed in res:
        if per_seed is None:
            out[corpus][name] = None
            continue
        mean, sd = aggregate(per_seed)
        out[corpus][name] = {"group": C.ROWS[name][1], "n_seeds": len(per_seed), "mean": mean, "sd": sd,
                             "per_seed": per_seed}
    C.dump(C.OUT / "e1_metrics.json", {
        "created": datetime.now().astimezone().isoformat(), "host": socket.gethostname(),
        "definitions": "experiments/20261212_halt_revision/e1_e5/README.md", "corpora": out})

    # summary: HALT against the strongest row of each group, per column
    summ = {}
    for c in C.CORPORA:
        rows = {n: v for n, v in out[c].items() if v is not None}
        halt = rows["HALT (Ours)"]["mean"]
        summ[c] = {}
        for col in COLS:
            h = get(halt, col)
            e = {"halt": h}
            for grp, label in (("weak", "weak"), ("unimodal", "unimodal"), ("vlm", "vlm_table1"),
                               ("vlm_appendix", "dense_appendix_table"),
                               ("vlm_unpublished", "dense_unpublished_prompt")):
                cand = [(get(v["mean"], col), n) for n, v in rows.items() if v["group"] == grp]
                cand = [x for x in cand if x[0] is not None]
                if cand:
                    best = max(cand)
                    e[label] = {"best": best[0], "row": best[1], "halt_minus": h - best[0]}
            t1 = [(get(v["mean"], col), n) for n, v in rows.items() if v["group"] in ("weak", "unimodal", "vlm")]
            e["halt_rank_among_table1_rows"] = 1 + sum(x[0] > h for x in t1)
            e["n_table1_rows"] = len(t1) + 1
            summ[c]["/".join(col)] = e
    C.dump(C.OUT / "e1_summary.json", summ)

    for c in C.CORPORA:
        print(f"\n== {c}  (x100)")
        print("%-34s" % "row" + " ".join("%6s" % h for h in
              ("AP", "ROC", "W", "vMaxR", "vMaxA", "vTopR", "vTopA", "posAP", "posR", "oGmAP", "oGmR", "oGfAP",
               "oGfR", "m.1", "m.2", "m.3", "m.4", "m.5", "mAvg", "n.3", "n.7", "oic")))
        for n in names:
            v = out[c][n]
            if v is None:
                continue
            vals = [get(v["mean"], col) for col in COLS]
            print("%-34s" % n[:34] + " ".join("%6.1f" % (100 * x) if x is not None else "%6s" % "-" for x in vals))
        hv = out[c]["HALT (Ours)"]["mean"]["video"]
        if "pG_K8" in hv:
            print("HALT P(G|o,X) K=8: ROC %.1f AP %.1f | prior P(G|X): ROC %.1f AP %.1f" % (
                100 * hv["pG_K8"]["roc"], 100 * hv["pG_K8"]["ap"], 100 * hv["pG_K0"]["roc"], 100 * hv["pG_K0"]["ap"]))


if __name__ == "__main__":
    main()
