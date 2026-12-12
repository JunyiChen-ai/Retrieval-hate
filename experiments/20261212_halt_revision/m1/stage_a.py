"""[M1] Stage A replay: weighted composite likelihood for nested (correlated) VLM answers, on existing revision-7
checkpoints, no retraining. Policy = official HALT (cpolicy.run_batch order="frame_eig_chain", plan="wave"); the
only change is cpolicy's ll_weight hook: each answered node's log-likelihood row is multiplied by a weight in [0, 1]
recomputed after every answer. One trajectory to the full tree per (trial, variant, split) gives every budget.

Trials: per corpus and seed, the test-selected trial (Reading O: argmax test (AP + ROC) / 2 at 8 calls of the
official policy, from runs/20261130_dynamic_query/replay) and the validation-selected trial (same on validation).
Metrics: the unified evaluator (hc.frame_metrics), scores rounded to 6 decimals as in replay_all.py. Diagnostics
(not evaluator metrics, sklearn): video-level ROC of P(G = 1 | answers) and pooled AP on hateful videos only."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qtl import cpolicy, data as qdata, policy, prior_weight as pweight  # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
BUDGETS = (1, 2, 4, 8, 16, 32, 64, 100000)                            # 100000 = full tree
SEEDS = (234, 2025, 3407)


def _cover(a, b, T):
    c = np.zeros(T + 1)
    np.add.at(c, a, 1.0)
    np.add.at(c, b, -1.0)
    return np.cumsum(c)[:T]                                           # asked nodes covering each second


def _mean_over(x, a, b):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    return (cs[b] - cs[a]) / np.maximum(b - a, 1)


def make_weight(name):
    """Weight rules. m_n = mean over the node's seconds of the number of asked nodes covering the second (>= 1)."""
    name = name[2:] if name.startswith("g_") else name    # g_<rule>: the rule's weights on the video state only
    kind, _, arg = name.partition(":")
    x = float(arg) if arg else None
    if kind == "base":
        return None
    if kind == "kish":            # equicorrelated answers with residual correlation x: weight 1 / (1 + (m - 1) x)
        return lambda a, b, w, T: 1.0 / (1.0 + (_mean_over(_cover(a, b, T), a, b) - 1.0) * x)
    if kind == "pow":             # weight m^-x (attempt 1)
        return lambda a, b, w, T: _mean_over(_cover(a, b, T), a, b) ** (-x)
    if kind == "one":             # total weight 1 over the video's answers (their mean log-likelihood)
        return lambda a, b, w, T: np.full(len(a), 1.0 / len(a))
    if kind == "fnorm":           # every second's total answer weight is 1: weight = mean over the node of 1 / cover
        return lambda a, b, w, T: _mean_over(1.0 / np.maximum(_cover(a, b, T), 1.0), a, b)
    if kind == "wave":            # first wave weight 1, later waves x (attempt 2)
        return lambda a, b, w, T: np.where(w <= w.min(), 1.0, x)
    if kind == "wavegeo":         # wave j (0-based from the first answered wave) weight x^j
        return lambda a, b, w, T: x ** (w - w.min()).astype(np.float64)
    if kind == "replace":         # a node keeps the fraction of its seconds not covered by an asked node inside it
        def f(a, b, w, T):
            out = np.ones(len(a))
            for i in range(len(a)):
                inside = (a >= a[i]) & (b <= b[i]) & ((b - a) < (b[i] - a[i]))
                if inside.any():
                    out[i] = 1.0 - _cover(a[inside], b[inside], T)[a[i]:b[i]].clip(max=1.0).mean()
            return out
        return f
    raise ValueError(name)


def split_refit(var):
    """c_<rule>: the rule in the posterior and the prior weight c re-estimated under the same weighted likelihood of
    the validation videos' cached answers (label-free); conly_<rule>: the re-estimated c with unweighted inference.
    Returns (inference variant, rule of the re-estimation or None)."""
    if var.startswith("c_"):
        return var[2:], var[2:]
    if var.startswith("conly_"):
        return "base", var[6:]
    return var, None


def weight_args(var):
    """s_<x>_<y>: kish:x weights on the video state, kish:y weights on the within-video posteriors."""
    if var == "base":
        return {}
    if var.startswith("s_"):
        x, y = var[2:].split("_")
        if y.endswith("x"):       # the whole-video node carries no within-video information: it keeps weight 1 and
            r = float(y[:-1])     # is not counted in the coverage of the other nodes
            def loc(a, b, w, T):
                root = (a == 0) & (b >= T)
                out = np.ones(len(a))
                if (~root).any():
                    aa, bb = a[~root], b[~root]
                    out[~root] = 1.0 / (1.0 + (np.maximum(_mean_over(_cover(aa, bb, T), aa, bb), 1.0) - 1.0) * r)
                return out
            return {"ll_weight": make_weight(f"kish:{x}"), "ll_weight_scope": "video", "ll_weight_loc": loc}
        return {"ll_weight": make_weight(f"kish:{x}"), "ll_weight_scope": "video",
                "ll_weight_loc": make_weight(f"kish:{y}") if float(y) > 0 else None}
    return {"ll_weight": make_weight(var), "ll_weight_scope": "video" if var.startswith("g_") else "all"}


def select_trials(corpus):
    sel = {}
    for s in SEEDS:
        rs = []
        for f in sorted((ROOT / "runs/20261130_dynamic_query/replay" / corpus / f"seed{s}").glob("trial*.json")):
            r = json.loads(f.read_text())
            rs.append((r["trial"], r["budgets"]["8"]))
        assert len(rs) == 20
        for tag, sp in (("O", "test"), ("V", "val")):
            best = max(rs, key=lambda t: t[1][sp]["pooled_ap"] + t[1][sp]["pooled_roc"])
            sel.setdefault(best[0], []).append(f"{tag}{s}")
    return sel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=("hatemm", "hateclipseg", "dehate"), required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "val"])
    ap.add_argument("--all-trials", action="store_true", help="every trial of --seeds instead of the O / V trials")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-root", default="runs/20261212_halt_revision/m1/stage_a")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    od = (ROOT / a.out_root / a.corpus).resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / f"run_{os.getpid()}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, a.variants, flush=True)

    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids_of = {sp: list(ids[sp]) for sp in ("val", "test")}
    hate = {sp: {v for v in vs if labels[v] == 1} for sp, vs in vids_of.items()}
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(a.corpus, "soft_both")
    store = qdata.Store(a.corpus, vids_of["val"] + vids_of["test"], ["bert"])
    sel = select_trials(a.corpus)
    if a.all_trials:
        sel = {str(t): sel.get(str(t), []) for s_ in a.seeds for t in sorted(
            (ROOT / "runs/20261110_prior_weight/search_first_level" / a.corpus / f"seed{s_}").glob("trial*"))
            if t.is_dir()}
    for trial_s, tags in sel.items():
        trial = ROOT / Path(trial_s).relative_to(Path(trial_s).parents[5]) if Path(trial_s).is_absolute() else ROOT / trial_s
        name = f"seed{trial.parent.name[4:]}_{trial.name}"
        todo = [v for v in a.variants if not (od / f"{name}__{v}.json").exists()]
        if not todo:
            continue
        summary, cfg, model, am, chain = load_trial(trial, a.device, answers, ids, model_factory=make_model)
        w = load_prior_weight(trial)
        pri = {}
        with torch.no_grad():
            for v in vids_of["val"] + vids_of["test"]:
                pri[v] = policy.video_prior_nodes(model, store, v, a.device)
        for var in todo:
            t0 = time.time()
            res = {"trial": str(trial.relative_to(ROOT)), "tags": tags, "corpus": a.corpus, "variant": var,
                   "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(), "budgets": {}}
            ivar, refit = split_refit(var)
            w_var = w
            if refit is not None:
                pw = pweight.fit({v: pri[v] for v in vids_of["val"]}, store, vids_of["val"], am, chain, answers,
                                 a.device, mode="loc", ll_weight=make_weight(refit))
                res["prior_weight_saved"], res["prior_weight_refit"] = list(w), pw
                w_var = pweight.as_tuple(pw)
            for sp in a.splits:
                vids = vids_of[sp]
                runs = {}
                for i in range(0, len(vids), 64):
                    runs.update(cpolicy.run_batch(
                        model, store, vids[i:i + 64], am, chain, answers, cfg["categories"], max(BUDGETS), a.device,
                        order="frame_eig_chain", plan="wave", prior_weight=w_var, priors=pri,
                        **weight_args(ivar)))
                y = np.asarray([labels[v] for v in vids])
                for B in BUDGETS:
                    sc, calls, pg = {}, [], []
                    for v in vids:
                        sv = runs[v]["scores"]
                        k = min(B, len(sv) - 1)
                        sc[v] = np.round(np.asarray(sv[k], dtype=np.float64), 6)
                        calls.append(min(B, len(runs[v]["asked"])))
                        pg.append(runs[v]["p_G"][k])
                    m = hc.frame_metrics(sc, gt[sp], hate[sp])
                    r = {k: float(m[k]) for k in METS}
                    r["mean_calls"] = float(np.mean(calls))
                    # prequential score (label-free): summed log predictive probability of the first B observed
                    # answers of a video, each under the posterior before it; mean over videos, and per call
                    lp = [np.asarray(runs[v].get("log_pred", []))[:B] for v in vids]
                    r["log_pred"] = float(np.mean([x.sum() for x in lp]))
                    r["log_pred_per_call"] = float(sum(x.sum() for x in lp) / max(sum(len(x) for x in lp), 1))
                    r["video_roc_pG"] = float(roc_auc_score(y, pg))
                    yp = np.concatenate([np.asarray(gt[sp][v])[:len(sc[v])] for v in vids if v in hate[sp]])
                    spos = np.concatenate([sc[v][:len(np.asarray(gt[sp][v]))] for v in vids if v in hate[sp]])
                    r["pos_only_ap"] = float(average_precision_score(yp, spos)) if len(yp) == len(spos) else None
                    r["mean_pG_neg"] = float(np.mean([p for p, l in zip(pg, y) if l == 0])) if (y == 0).any() else None
                    r["mean_pG_pos"] = float(np.mean([p for p, l in zip(pg, y) if l == 1]))
                    res["budgets"].setdefault("full" if B == 100000 else str(B), {})[sp] = r
            (od / f"{name}__{var}.json").write_text(json.dumps(res, indent=1) + "\n")
            b8, bf = res["budgets"]["8"], res["budgets"]["full"]
            print(f"{a.corpus} {name} {tags} {var} {time.time() - t0:.0f}s | test AP " + " ".join(
                f"{res['budgets'][k]['test']['pooled_ap']:.4f}" for k in ("8", "16", "32", "64", "full")), flush=True)
    print("DONE", a.corpus, flush=True)


if __name__ == "__main__":
    main()
