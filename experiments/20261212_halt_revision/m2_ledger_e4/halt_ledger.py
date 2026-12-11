"""[M2] step 1: VLM-call ledger of the official HALT (soft_both_p1 answers of Qwen2.5-VL-7B on the query tree).
CPU only; reads data/vlm_tree/<Corpus>/soft_both_p1*.jsonl, the cohort split files, the revision-7 run logs and the
frame_eig_chain + wave replay outputs. Writes one JSON. No hashes.

  ~/miniconda3/envs/HateVideo/bin/python experiments/20261212_halt_revision/m2_ledger_e4/halt_ledger.py

Call categories (which code reads which cached answers; src/qtl/train.py unless stated):
  edges   data.soft_edges (data.py:149): the 7 quantile edges of P(Yes) use every answered node of every training video.
  a       qtree.fit_anchored_shared (qtree.py:217): theta_0 and omega use every answered node of the normal
          (label 0) training videos.
  b       same function: theta_1 uses the root answer of every hateful training video.
  c       training loss: train_obs (train.py:246) = qdata.observed(answers[v]) = every answered node of every training
          video; the loss term (train.py:409-431) is lo1 for hateful and lo0 for normal videos. lo0 does not depend on
          the network (G = 0 fixes every node to state 0; the answer model is frozen), so only the hateful videos'
          nodes carry gradient.
  d       prior_weight.fit mode "loc" (prior_weight.py:_chunks): c* reads every answered node of every validation
          video, after every epoch; the checkpoint choice runs the policy for val_budget = 8 cached answers per
          validation video per epoch (train.py:468-474).
  e       test: min(8, number of queryable nodes) answers per video (cpolicy.run_batch).
"""
from __future__ import annotations

import glob
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "reproduction_baselines"))
import hier_evidence_common as hc                      # noqa: E402
from hate_common import data as hdata                  # noqa: E402

OUT = ROOT / "runs/20261212_halt_revision/m2_ledger_e4"
CORPUS_DIR = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
K = 8
# extraction logs of soft_both_p1 (last progress line of each log, read 2026-12-12 over ssh; calls and calls/s are
# printed by extract_tree_soft.py:319-321, the clock starts after the model is loaded and includes frame loading)
EXTRACT_LOG = {
    "hatemm": [{"host": "uoa-lab1", "log": "runs/20260929_query_paradigm_r5/extract/hatemm_both_0of1_sc474397.log",
                "videos": 1068, "calls": 63963, "calls_per_s": 24.2}],
    "hateclipseg": [{"host": "uoa-lab1", "log": "runs/20260929_query_paradigm_r5/extract/hateclipseg_both_0of1_sc474397.log",
                     "videos": 391, "calls": 39714, "calls_per_s": 23.0,
                     "note": "2 more videos (254 calls) were written by the functional check before this run"}],
    "dehate": [{"host": "uoa-lab3", "log": "runs/20260929_query_paradigm_r5/extract/dehate_both_0of2_sc474398.log",
                "videos": 3344, "calls": 137360, "calls_per_s": 21.8},
               {"host": "uoa-lab3", "log": "runs/20260929_query_paradigm_r5/extract/dehate_both_1of2_sc474398.log",
                "videos": 3344, "calls": 131630, "calls_per_s": 22.5}],
}


def cohort(c):
    try:
        labels, ids, _gt, _ = hc.load_fixed_cohort(c)
        return labels, {s: list(ids[s]) for s in ("train", "val", "test")}, "load_fixed_cohort"
    except ValueError as e:      # feature cache missing on this disk: same split / GT logic without the feature check
        labels = hdata.load_labels(c)
        ids = {s: hdata.load_split(c, s) for s in ("train", "val", "test")}
        for s in ("val", "test"):
            g = hdata.gt_arrays(c, s)
            ids[s] = [v for v in ids[s] if v in g]
        if c == "dehate":
            ids["train"] = [v for v in ids["train"] if v != "8bAfN6vXoIZp"]
        return labels, ids, "fallback (%s)" % e


def load_nodes(c):
    """video -> (T, [(a, b, answered)])"""
    out = {}
    files = sorted(glob.glob(str(ROOT / "data/vlm_tree" / CORPUS_DIR[c] / "soft_both_p1[.]*jsonl")))
    for p in files:
        for line in open(p):
            r = json.loads(line)
            if r["id"] not in out:
                out[r["id"]] = (int(r["T"]), [(int(a), int(b), o is not None) for a, b, o, _ in r["nodes"]])
    return out, [os.path.relpath(p, ROOT) for p in files]


def stats(x):
    x = np.asarray(x, dtype=float)
    return {"sum": int(x.sum()), "mean": float(x.mean()), "median": float(np.median(x)), "min": int(x.min()),
            "max": int(x.max())} if len(x) else {"sum": 0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "run.log", "w")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")

    say("host %s | %s | halt_ledger.py (CPU)" % (socket.gethostname(), time.strftime("%Y-%m-%d %H:%M:%S %z")))
    res = {}
    for c in ("hatemm", "hateclipseg", "dehate"):
        labels, ids, how = cohort(c)
        nodes, files = load_nodes(c)
        r = {"cohort_source": how, "answer_files": files, "videos_in_cache": len(nodes),
             "cache_total_calls": int(sum(len(n) for _, n in nodes.values())),
             "cache_unanswered": int(sum(not ok for _, n in nodes.values() for _, _, ok in n)), "splits": {}}
        for sp in ("train", "val", "test"):
            assert all(v in nodes for v in ids[sp]), "video without answers"
            for cls, name in ((0, "normal"), (1, "hateful")):
                vs = [v for v in ids[sp] if int(labels[v]) == cls]
                n_nodes = [sum(ok for _, _, ok in nodes[v][1]) for v in vs]
                roots = sum(any(a == 0 and b == nodes[v][0] and ok for a, b, ok in nodes[v][1]) for v in vs)
                r["splits"]["%s_%s" % (sp, name)] = {
                    "videos": len(vs), "seconds": stats([nodes[v][0] for v in vs]), "nodes": stats(n_nodes),
                    "videos_with_root_answer": int(roots), "videos_without_any_node": int(sum(n == 0 for n in n_nodes)),
                    "calls_at_K8": int(sum(min(K, n) for n in n_nodes)),
                    "calls_at_K16": int(sum(min(16, n) for n in n_nodes))}
        S = r["splits"]
        n_tr = S["train_normal"]["videos"] + S["train_hateful"]["videos"]
        n_va = S["val_normal"]["videos"] + S["val_hateful"]["videos"]
        n_te = S["test_normal"]["videos"] + S["test_hateful"]["videos"]
        tr_full = S["train_normal"]["nodes"]["sum"] + S["train_hateful"]["nodes"]["sum"]
        va_full = S["val_normal"]["nodes"]["sum"] + S["val_hateful"]["nodes"]["sum"]
        te_full = S["test_normal"]["nodes"]["sum"] + S["test_hateful"]["nodes"]["sum"]
        te_k8 = S["test_normal"]["calls_at_K8"] + S["test_hateful"]["calls_at_K8"]
        va_k8 = S["val_normal"]["calls_at_K8"] + S["val_hateful"]["calls_at_K8"]
        L = {
            "a_theta0_omega_normal_train_nodes": S["train_normal"]["nodes"]["sum"],
            "b_theta1_hateful_train_roots": S["train_hateful"]["videos_with_root_answer"],
            "c_loss_hateful_train_nodes_sum_Qi": S["train_hateful"]["nodes"]["sum"],
            "c_loss_normal_train_nodes_read_no_gradient": S["train_normal"]["nodes"]["sum"],
            "edges_quantiles_all_train_nodes": tr_full,
            "train_distinct_calls_read_by_code": tr_full,
            "d_cstar_val_nodes_all": va_full,
            "d_checkpoint_selection_val_calls_per_epoch_K8": va_k8,
            "val_distinct_calls_read_by_code": va_full,
            "e_test_calls_K8": te_k8,
            "e_test_mean_calls_K8": te_k8 / n_te,
            "e_test_mean_calls_K16": (S["test_normal"]["calls_at_K16"] + S["test_hateful"]["calls_at_K16"]) / n_te,
            "f_extracted_train": tr_full, "f_extracted_val": va_full, "f_extracted_test_full_tree": te_full,
            "f_extracted_cohort_total": tr_full + va_full + te_full,
            "f_extracted_outside_cohort": r["cache_total_calls"] - (tr_full + va_full + te_full),
            "needed_one_off_train_plus_val": tr_full + va_full,
            "needed_lifetime_train_val_testK8": tr_full + va_full + te_k8,
            "videos_train_val_test": [n_tr, n_va, n_te],
            "per_training_video_mean_calls": tr_full / n_tr,
            "per_validation_video_mean_calls": va_full / n_va,
            "per_test_video_full_tree_mean_calls": te_full / n_te,
            "one_off_calls_per_train_video": (tr_full + va_full) / n_tr,
        }
        # GPU time of the extraction from the extraction logs' own throughput
        ex = EXTRACT_LOG[c]
        sec = sum(e["calls"] / e["calls_per_s"] for e in ex)
        calls_logged = sum(e["calls"] for e in ex)
        spc = sec / calls_logged
        L["gpu"] = {
            "source": "last progress line of the extraction logs (calls and calls/s), RTX 5090, vLLM batched; excludes "
                      "model load", "logs": ex, "logged_calls": calls_logged, "logged_seconds": sec,
            "seconds_per_call": spc, "gpu_hours_all_extracted": r["cache_total_calls"] * spc / 3600,
            "gpu_hours_train": tr_full * spc / 3600, "gpu_hours_val": va_full * spc / 3600,
            "gpu_hours_test_full_tree": te_full * spc / 3600, "gpu_hours_test_K8_batched_rate": te_k8 * spc / 3600,
            "note": "per-split hours = split calls x the corpus's logged seconds per call (the logs do not time splits "
                    "separately); the K=8 figure applies the batched offline rate, sequential deployment is slower"}
        # cross-checks against the revision-7 training logs and the replay outputs
        chk = {}
        t0 = ROOT / "runs/20261110_prior_weight/search_first_level" / c / "seed234" / "trial0" / "run.log"
        if t0.exists():
            for line in open(t0):
                if line.startswith("videos train/val/test") or line.startswith("anchored answer model"):
                    chk.setdefault("r7_run_log", []).append(line.strip())
            chk["r7_run_log_path"] = os.path.relpath(t0, ROOT)
        calls8, calls16 = [], []
        for p in sorted(glob.glob(str(ROOT / "runs/20261130_dynamic_query/replay" / c / "seed*" / "trial*.json"))):
            b = json.load(open(p))["budgets"]
            calls8.append(b["8"]["test_mean_calls"])
            calls16.append(b["16"]["test_mean_calls"])
        if calls8:
            chk["replay_test_mean_calls_K8"] = {"n_trials": len(calls8), "min": min(calls8), "max": max(calls8)}
            chk["replay_test_mean_calls_K16"] = {"n_trials": len(calls16), "min": min(calls16), "max": max(calls16)}
        r["ledger"], r["checks"] = L, chk
        res[c] = r
        say("== %s (%s)" % (c, how))
        for k, v in S.items():
            say("  %-14s videos %5d | nodes sum %7d mean %7.2f median %5.0f max %5d | seconds mean %6.1f | roots %d | "
                "no node %d" % (k, v["videos"], v["nodes"]["sum"], v["nodes"].get("mean", 0), v["nodes"].get("median", 0),
                                v["nodes"].get("max", 0), v["seconds"].get("mean", 0), v["videos_with_root_answer"],
                                v["videos_without_any_node"]))
        for k, v in L.items():
            if k != "gpu":
                say("  %-44s %s" % (k, v))
        say("  gpu: %.4f s/call; hours train %.3f val %.3f test full %.3f all extracted %.3f" % (
            spc, L["gpu"]["gpu_hours_train"], L["gpu"]["gpu_hours_val"], L["gpu"]["gpu_hours_test_full_tree"],
            L["gpu"]["gpu_hours_all_extracted"]))
        say("  checks: %s" % json.dumps(chk))
    with open(OUT / "halt_ledger.json", "w") as fh:
        json.dump(res, fh, indent=1)
    say("DONE -> %s" % (OUT / "halt_ledger.json"))


if __name__ == "__main__":
    main()
