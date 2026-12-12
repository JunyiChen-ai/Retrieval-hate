"""W2 attribution, experiments A, B, D (README.md): CPU replays of the revision-7 checkpoints (O = test-selected and
V = validation-selected trial per seed) through the official policy and exact posterior
(cpolicy.run_batch, order="frame_eig_chain", plan="wave", fitted prior weights), one trajectory to the full tree per
(trial, variant, split). No retraining, no VLM call. A variant changes only what is listed:

  real       cached answers, base inference (must equal m1/stage_a.py `base`)                test + val
  kish       cached answers, m1 weight rule kish:0.5 (must equal m1 `kish:0.5`)              test + val
  nowave     cached answers, plan=None (pure greedy, same order), base inference             test
  A1_r<i>    answers permuted within split x state x length (x hateful fraction) strata      test
  A2_r<i>    answers sampled independently from the checkpoint's answer table given state    test
  A3_r<i>    answers permuted inside each video among nodes of equal state and length bin    test
  A4_r<i>    A1 with the state-1 nodes drawn from the state-0 answers of the same length     test
  A5_r<i>    A1 with the strata also split by the tercile of the video's prior P(G)           test

The resampled arms (labels used only to build the answer sets; common.py) pass a replaced `answers` dict to
run_batch; the checkpoint, its answer table (length standardisation from the real training answers), the prior
weights and the policy are untouched.

Output: runs/20261212_halt_revision/w2_attribution/replay/<corpus>/seed<s>_trial<k>__<variant>.json: per budget and
split the evaluator metrics, calibration (experiment B) and asked-node statistics (experiment D). No per-video
arrays are saved."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import common as C
from qtl import cpolicy, data as qdata, policy                        # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

ARMS = ("A1", "A2", "A3", "A4", "A5")
VARIANTS = ["real", "kish", "nowave"] + [f"{a}_r{i}" for a in ARMS for i in range(C.N_RESAMPLE)]


def evaluate(runs, vids, labels, gt, hate, B, T_of, level_of, resid_tab, resid_emp, bins):
    sc, raw, pg = {}, {}, []
    for v in vids:
        sv = runs[v]["scores"]
        k = min(B, len(sv) - 1)
        raw[v] = np.asarray(sv[k], dtype=np.float64)
        sc[v] = np.round(raw[v], 6)
        pg.append(float(runs[v]["p_G"][k]))
    m = hc.frame_metrics(sc, gt, hate)                                # the unified evaluator, as m1/stage_a.py
    r = {k: float(m[k]) for k in C.METS}
    y = np.asarray([labels[v] for v in vids])
    pg = np.asarray(pg)
    r["video_roc_pG"] = float(roc_auc_score(y, pg))                   # diagnostics below: not evaluator output
    n = {v: min(len(raw[v]), len(np.asarray(gt[v]))) for v in vids}
    ysec = np.concatenate([np.asarray(gt[v])[:n[v]] for v in vids]).astype(np.float64)
    psec = np.concatenate([raw[v][:n[v]] for v in vids])
    in_hate = np.concatenate([np.full(n[v], v in hate) for v in vids])
    r["pos_only_ap"] = float(average_precision_score(ysec[in_hate], np.round(psec[in_hate], 6)))
    r["calib_second"] = C.calibration(psec, ysec, bins)
    r["calib_video"] = C.calibration(pg, y, bins)
    r["mean_p_pos_seconds"] = float(psec[ysec == 1].mean())
    k = (ysec == 0) & in_hate
    r["mean_p_clean_seconds_hateful_videos"] = float(psec[k].mean()) if k.any() else None
    r["mean_p_seconds_normal_videos"] = float(psec[~in_hate].mean()) if (~in_hate).any() else None
    r["mean_pG_pos"] = float(pg[y == 1].mean())
    r["mean_pG_neg"] = float(pg[y == 0].mean()) if (y == 0).any() else None
    r["asked"] = C.asked_stats(runs, vids, T_of, B, level_of, resid_tab, resid_emp)
    r["mean_calls"] = r["asked"]["mean_calls"]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--part", default="0/1", help="i/n: the trials whose index (sorted) is i modulo n")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    for v in a.variants:
        assert v in VARIANTS, v
    torch.set_num_threads(a.threads)
    part, n_part = (int(x) for x in a.part.split("/"))
    od = C.OUT / "replay" / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"run_{a.corpus}_{part}of{n_part}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, "part", a.part,
          a.variants, flush=True)

    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids_of = {sp: list(ids[sp]) for sp in ("val", "test")}
    hate = {sp: {v for v in vs if labels[v] == 1} for sp, vs in vids_of.items()}
    qdata.configure_source("soft_both", 8)
    answers, T_ans = qdata.load_answers(a.corpus, "soft_both")
    store = qdata.Store(a.corpus, vids_of["val"] + vids_of["test"], ["bert"])
    T_of = store.T
    bad = [v for v in vids_of["val"] + vids_of["test"] if T_ans[v] != T_of[v]]
    assert not bad, ("answer tree length differs from the feature length", bad[:5])
    nt = {sp: C.node_table(vids_of[sp], labels, gt[sp], answers, T_of) for sp in ("val", "test")}
    for sp in ("val", "test"):
        pos_no_span = [v for v in vids_of[sp] if labels[v] == 1 and not np.asarray(gt[sp][v]).any()]
        neg_with_span = [v for v in vids_of[sp] if labels[v] == 0 and np.asarray(gt[sp][v]).any()]
        print(a.corpus, sp, "videos", len(vids_of[sp]), "hateful", len(hate[sp]), "answered nodes", len(nt[sp]["a"]),
              "by state", np.bincount(nt[sp]["state"], minlength=3).tolist(), "hateful videos without a hateful second",
              len(pos_no_span), "non-hateful videos with a hateful second", len(neg_with_span), flush=True)

    sel = sorted(C.select_trials(a.corpus).items())
    for ti, (trial_s, tags) in enumerate(sel):
        if ti % n_part != part:
            continue
        trial = C.trial_path(trial_s)
        seed, tnum = int(trial.parent.name[4:]), int(trial.name[5:])
        name = f"seed{seed}_{trial.name}"
        todo = [v for v in a.variants if not (od / f"{name}__{v}.json").exists()]
        if not todo:
            continue
        summary, cfg, model, am, chain = load_trial(trial, a.device, answers, ids, model_factory=make_model)
        w = load_prior_weight(trial)
        pri = {}
        with torch.no_grad():
            for v in vids_of["val"] + vids_of["test"]:
                pri[v] = policy.video_prior_nodes(model, store, v, a.device)
        # the answer table as the policy sees it: per video (queryable nodes, 3 states, levels)
        askers = {v: policy.Asker(cpolicy._vt(T_of[v]), am, cfg["categories"]) for v in vids_of["val"] + vids_of["test"]}
        lev = np.arange(askers[vids_of["test"][0]].po_s.shape[2], dtype=np.float64)

        def table_row(v, a_, b_, s):
            ak = askers[v]
            return ak.po_s[ak.qpos[int(ak.vt.tr["index"][(a_, b_)])], s]

        for var in todo:
            t0 = time.time()
            res = {"trial": str(trial.relative_to(C.ROOT)), "tags": tags, "corpus": a.corpus, "variant": var,
                   "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
                   "prior_weight_abc": list(w), "n_state": int(cfg["n_state"]), "budgets": {}}
            kw = {"order": "frame_eig_chain", "plan": "wave"}
            splits = ["test"]
            if var == "real":
                splits = ["test", "val"]
            elif var == "kish":
                splits = ["test", "val"]
                kw.update(ll_weight=C.kish(0.5), ll_weight_scope="all")
            elif var == "nowave":
                kw["plan"] = None
            for sp in splits:
                vids = vids_of[sp]
                ans = answers
                if var[:2] in ARMS:
                    arm, r_i = var[:2], int(var.split("_r")[1])
                    if arm == "A2":
                        rng = np.random.default_rng([20261212, 2, r_i, seed, tnum])
                        ans, info = C.resample_a2(vids, answers, nt[sp], rng,
                                                  lambda i, a_, b_, s: table_row(vids[i], a_, b_, s))
                    elif arm == "A3":
                        ans, info = C.resample_a3(vids, answers, nt[sp], np.random.default_rng([20261212, 3, r_i]))
                    elif arm == "A5":                                # tercile of the weighted prior P(G) per label class
                        g = np.array([w[0] * pri[v][1] + w[1] for v in vids])
                        yv = np.array([labels[v] for v in vids])
                        gb = np.zeros(len(vids), dtype=np.int64)
                        for c_ in (0, 1):
                            if (yv == c_).any():
                                gb[yv == c_] = np.searchsorted(np.quantile(g[yv == c_], [1 / 3, 2 / 3]), g[yv == c_])
                        ans, info = C.resample_a1(vids, answers, nt[sp], 1000 + r_i, gbin=gb[nt[sp]["vid"]])
                    else:                                             # A1 / A4: the same answer set for every trial
                        ans, info = {"A1": C.resample_a1, "A4": C.resample_a4}[arm](vids, answers, nt[sp], r_i)
                    res["resample"] = info
                # residuals of the answers this run reads (experiment D): against the table's expected level given
                # the true state, and against the stratum mean (split x state x length bin) of these answers
                nt_run = C.node_table(vids, labels, gt[sp], ans, T_of)
                key = nt_run["state"] * 10 + nt_run["lbin"]
                emp = {int(k): float(nt_run["level"][key == k].mean()) for k in np.unique(key)}

                def resid_tab(v, a_, b_, l, sp=sp):
                    s, _ = C.node_state(labels[v], gt[sp][v], a_, b_)
                    return float(l) - float(table_row(v, a_, b_, s) @ lev)

                def resid_emp(v, a_, b_, l, sp=sp, emp=emp):
                    s, _ = C.node_state(labels[v], gt[sp][v], a_, b_)
                    return float(l) - emp[s * 10 + C.len_bin(b_ - a_)]

                def level_of(v, ans=ans):
                    return {k: (None if o is None else int(np.asarray(o)[0])) for k, o in ans[v].items()}

                runs = {}
                for i in range(0, len(vids), 64):                    # batches as m1/stage_a.py
                    runs.update(cpolicy.run_batch(
                        model, store, vids[i:i + 64], am, chain, ans, cfg["categories"], max(C.BUDGETS), a.device,
                        prior_weight=w, priors=pri, **kw))
                for B in C.BUDGETS:
                    res["budgets"].setdefault(C.budget_key(B), {})[sp] = evaluate(
                        runs, vids, labels, gt[sp], hate[sp], B, T_of, level_of, resid_tab, resid_emp,
                        bins=var in ("real", "kish"))
                del runs
            (od / f"{name}__{var}.json").write_text(json.dumps(res, indent=1) + "\n")
            print(f"{a.corpus} {name} {tags} {var} {time.time() - t0:.0f}s | test AP " + " ".join(
                f"{res['budgets'][k]['test']['pooled_ap']:.4f}" for k in ("8", "16", "32", "64", "full")), flush=True)
    print("DONE", a.corpus, a.part, flush=True)


if __name__ == "__main__":
    main()
