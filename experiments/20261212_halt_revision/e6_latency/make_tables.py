"""[E6] tables from the outputs of halt_policy.py and vlm_timing.py (CPU, no model).

    python make_tables.py
Reads runs/20261212_halt_revision/e6_latency/{plan_<corpus>.json, <model>/halt_<corpus>.json,
<model>/dense_<corpus>_w<W>_b<B>.json, <model>/load.json}; writes tables.md and summary.json there.
All latencies are means over the corpus's videos (seconds per video unless marked ms); medians are in summary.json.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "20261212_halt_revision" / "e6_latency"
CORPORA = (("hatemm", "HateMM"), ("hateclipseg", "HateClipSeg"), ("dehate", "DeHate"))
MODELS = (("qwen25", "Qwen2.5-VL-7B"), ("qwen3", "Qwen3-VL-8B"))
WINDOWS = (4, 8, 16, 32)


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def stat(rows, key):
    x = np.asarray([r[key] for r in rows], dtype=np.float64)
    return {"mean": float(x.mean()), "median": float(np.median(x))}


def main():
    S = {"halt": {}, "dense": {}, "load_s": {}}
    L = []
    for mk, mn in MODELS:
        ld = load(OUT / mk / "load.json")
        if ld:
            S["load_s"][mn] = ld["load_s"]
    # ---- HALT components
    L += ["## Table 1. HALT (K = 8), components, mean per video", "",
          "| corpus | videos | mean length (s) | calls / video | cached-feature read (ms) | backbone forward + prior (ms) "
          "| inside-outside + question selection, 8 steps (ms) | 8 serial VLM calls, Qwen2.5-VL-7B (s) | of which frame "
          "read + resize / processor / forward (s) | s per VLM call | total (s) | VLM share of total |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ck, cn in CORPORA:
        plan = load(OUT / f"plan_{ck}.json")
        if plan is None:
            continue
        pr = list(plan["videos"].values())
        h = {"n": len(pr), "T": stat(pr, "T"), "feature_read_ms": stat(pr, "feature_read_ms"),
             "prior_ms": stat(pr, "prior_ms"), "policy_ms": stat(pr, "policy_ms"),
             "calls": float(np.mean([len(r["asked"]) for r in pr])), "trial": plan["trial"], "vlm": {}}
        for mk, mn in MODELS:
            hv = load(OUT / mk / f"halt_{ck}.json")
            if hv is None:
                continue
            vr = list(hv["videos"].values())
            d = {k: stat(vr, k) for k in ("total_s", "load_s", "proc_s", "fwd_s")}
            d["calls"] = float(np.mean([r["n_calls"] for r in vr]))
            d["s_per_call"] = float(sum(r["total_s"] for r in vr) / sum(r["n_calls"] for r in vr))
            d["tokens_per_call"] = float(np.mean([t for r in vr for t in r["n_tokens"]]))
            pairs = [(p, q) for r in vr for p, q in zip(r["p_yes"], r["p_yes_cached"]) if q is not None]
            if pairs:
                p, q = np.asarray(pairs).T
                d["p_yes_vs_cache_mean_abs_diff"] = float(np.abs(p - q).mean())
                d["p_yes_vs_cache_same_side_of_half"] = float(((p > 0.5) == (q > 0.5)).mean())
            # total per video: non-VLM parts of the same video + its VLM calls
            tot = [plan["videos"][v]["prior_ms"] / 1e3 + plan["videos"][v]["policy_ms"] / 1e3
                   + plan["videos"][v]["feature_read_ms"] / 1e3 + r["total_s"] for v, r in hv["videos"].items()]
            d["total_with_policy_s"] = {"mean": float(np.mean(tot)), "median": float(np.median(tot))}
            d["peak_mem_gib"] = hv["peak_mem_gib"]
            d["proc_ms_per_frame"] = 1e3 * sum(r["proc_s"] for r in vr) / (4 * sum(r["n_calls"] for r in vr))
            d["total_no_proc_s"] = float(np.mean([t - r["proc_s"] for t, r in zip(tot, hv["videos"].values())]))
            h["vlm"][mn] = d
        S["halt"][cn] = h
        d = h["vlm"].get("Qwen2.5-VL-7B")
        if d:
            L.append("| %s | %d | %.0f | %.2f | %.1f | %.1f | %.1f | %.2f | %.2f / %.2f / %.2f | %.3f | %.2f | %.1f%% |" % (
                cn, h["n"], h["T"]["mean"], h["calls"], h["feature_read_ms"]["mean"], h["prior_ms"]["mean"],
                h["policy_ms"]["mean"], d["total_s"]["mean"], d["load_s"]["mean"], d["proc_s"]["mean"],
                d["fwd_s"]["mean"], d["s_per_call"], d["total_with_policy_s"]["mean"],
                100 * d["total_s"]["mean"] / d["total_with_policy_s"]["mean"]))
    L += ["", "HALT's prompts run on Qwen3-VL-8B (timing only; the questions are the ones chosen with Qwen2.5-VL-7B answers):", "",
          "| corpus | 8 serial VLM calls (s) | frame read + resize / processor / forward (s) | s per call | input tokens per call "
          "(Qwen2.5-VL-7B / Qwen3-VL-8B) | total (s) |", "|---|---|---|---|---|---|"]
    for ck, cn in CORPORA:
        h = S["halt"].get(cn, {"vlm": {}})
        d, d0 = h["vlm"].get("Qwen3-VL-8B"), h["vlm"].get("Qwen2.5-VL-7B")
        if d:
            L.append("| %s | %.2f | %.2f / %.2f / %.2f | %.3f | %s / %.0f | %.2f |" % (
                cn, d["total_s"]["mean"], d["load_s"]["mean"], d["proc_s"]["mean"], d["fwd_s"]["mean"], d["s_per_call"],
                "%.0f" % d0["tokens_per_call"] if d0 else "-", d["tokens_per_call"], d["total_with_policy_s"]["mean"]))
    # ---- dense
    for mk, mn in MODELS:
        for ck, cn in CORPORA:
            for w in WINDOWS:
                runs = {}
                for f in glob.glob(str(OUT / mk / f"dense_{ck}_w{w}_b*.json")):
                    runs[int(re.search(r"_b(\d+)\.json$", f).group(1))] = load(f)
                if not runs:
                    continue
                ok = {B: r for B, r in runs.items() if r["status"] == "ok"}
                oom = sorted(B for B, r in runs.items() if r["status"] != "ok")
                d = {"batches": {}, "oom_at": oom[0] if oom else None,
                     "max_calls_per_video": runs[min(runs)].get("max_calls_per_video")}
                z1 = ok[1]["videos"] if 1 in ok else None
                for B, r in sorted(ok.items()):
                    vr = list(r["videos"].values())
                    e = {k: stat(vr, k) for k in ("total_s", "load_s", "proc_s", "fwd_s")}
                    e["calls"] = float(np.mean([x["n_calls"] for x in vr]))
                    e["frames"] = float(np.mean([x["n_frames"] for x in vr]))
                    e["peak_mem_gib"] = r["peak_mem_gib"]
                    e["load_avg"] = [r["load_avg_start"][0], r["load_avg_end"][0]]
                    e["no_proc_s"] = float(np.mean([x["total_s"] - x["proc_s"] for x in vr]))
                    e["proc_ms_per_frame"] = 1e3 * sum(x["proc_s"] for x in vr) / sum(x["n_frames"] for x in vr)
                    if z1 is not None and B > 1:
                        e["max_abs_logodds_diff_vs_b1"] = float(max(
                            np.abs(np.asarray(x["z"]) - np.asarray(z1[v]["z"])).max() for v, x in r["videos"].items()))
                    d["batches"][B] = e
                if ok:
                    d["max_feasible_batch"] = max(ok)
                    d["fastest_batch"] = min(ok, key=lambda B: d["batches"][B]["total_s"]["mean"])
                    d["fastest_batch_no_proc"] = min(ok, key=lambda B: d["batches"][B]["no_proc_s"])
                S["dense"].setdefault(mn, {}).setdefault(cn, {})[w] = d
    L += ["", "## Table 2. Calls vs sequential latency vs batched latency, mean per video", "",
          "Sequential = one call at a time (batch 1). Batched = a video's windows in chunks of B. \"largest B\" = the largest "
          "B that ran; \"all\" means B covers every window of every video (larger B changes nothing), otherwise the next "
          "doubling ran out of GPU memory. HALT's calls depend on each other's answers and cannot be batched.", "",
          "| corpus | method | VLM | calls / video | sequential (s / video) | batched at largest B (s / video) | largest B "
          "| fastest B: s / video | peak GPU memory at largest B (GiB) | sequential vs HALT | fastest batched vs HALT |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ck, cn in CORPORA:
        h = S["halt"].get(cn)
        ref = None
        if h:
            for mn in ("Qwen2.5-VL-7B", "Qwen3-VL-8B"):
                d = h["vlm"].get(mn)
                if d:
                    t = d["total_with_policy_s"]["mean"]
                    ref = t if mn == "Qwen2.5-VL-7B" else ref
                    L.append("| %s | HALT, K = 8%s | %s | %.2f | %.2f | not batchable | - | - | %.1f | %s | - |" % (
                        cn, "" if mn == "Qwen2.5-VL-7B" else " (timing only)", mn, d["calls"], t, d["peak_mem_gib"],
                        "1.00x" if mn == "Qwen2.5-VL-7B" else "%.2fx" % (t / ref) if ref else "-"))
        for mk, mn in MODELS:
            for w in WINDOWS:
                d = S["dense"].get(mn, {}).get(cn, {}).get(w)
                if not d or not d["batches"]:
                    continue
                b1 = d["batches"].get(1)
                Bm, Bf = d["max_feasible_batch"], d["fastest_batch"]
                em, ef = d["batches"][Bm], d["batches"][Bf]
                tag = "%d (%s)" % (Bm, "out of memory at %d" % d["oom_at"] if d["oom_at"] else
                                   "all; max %s calls / video" % d["max_calls_per_video"])
                L.append("| %s | dense %d s | %s | %.1f | %s | %.2f | %s | %d: %.2f | %.1f | %s | %s |" % (
                    cn, w, mn, em["calls"], "%.2f" % b1["total_s"]["mean"] if b1 else "-", em["total_s"]["mean"], tag,
                    Bf, ef["total_s"]["mean"], em["peak_mem_gib"],
                    "%.2fx" % (b1["total_s"]["mean"] / ref) if (b1 and ref) else "-",
                    "%.2fx" % (ef["total_s"]["mean"] / ref) if ref else "-"))
    # the CPU-side processor time (chat template, image processor, tokeniser) varied up to 20x between settings with
    # the node's CPU load from other processes; Table 2b leaves it out on both sides
    L += ["", "## Table 2b. The same comparison without the CPU-side processor time, mean s per video", "",
          "Processor time (chat template, image resize / normalise, tokeniser; CPU) is left out for HALT and for dense: it "
          "changed by up to 20x between settings with the CPU load of other processes on the node (column \"processor ms / "
          "frame\"; about 1.5-2 ms / frame when undisturbed). What stays: frame read, GPU forward + read-out, and for HALT the "
          "feature read, backbone, inside-outside and question selection.", "",
          "| corpus | method | VLM | calls / video | sequential (s) | fastest batched: B, s | sequential vs HALT | fastest "
          "batched vs HALT | processor ms / frame at B = 1 |", "|---|---|---|---|---|---|---|---|---|"]
    for ck, cn in CORPORA:
        h = S["halt"].get(cn)
        ref = None
        if h:
            for mn in ("Qwen2.5-VL-7B", "Qwen3-VL-8B"):
                d = h["vlm"].get(mn)
                if d:
                    t = d["total_no_proc_s"]
                    ref = t if mn == "Qwen2.5-VL-7B" else ref
                    L.append("| %s | HALT, K = 8%s | %s | %.2f | %.2f | not batchable | %s | - | %.1f |" % (
                        cn, "" if mn == "Qwen2.5-VL-7B" else " (timing only)", mn, d["calls"], t,
                        "1.00x" if mn == "Qwen2.5-VL-7B" else "%.2fx" % (t / ref) if ref else "-", d["proc_ms_per_frame"]))
        for mk, mn in MODELS:
            for w in WINDOWS:
                d = S["dense"].get(mn, {}).get(cn, {}).get(w)
                if not d or not d["batches"] or 1 not in d["batches"]:
                    continue
                b1, Bf = d["batches"][1], d["fastest_batch_no_proc"]
                ef = d["batches"][Bf]
                L.append("| %s | dense %d s | %s | %.1f | %.2f | %d, %.2f | %s | %s | %.1f |" % (
                    cn, w, mn, b1["calls"], b1["no_proc_s"], Bf, ef["no_proc_s"],
                    "%.2fx" % (b1["no_proc_s"] / ref) if ref else "-", "%.2fx" % (ef["no_proc_s"] / ref) if ref else "-",
                    b1["proc_ms_per_frame"]))
    L += ["", "## Table 3. Dense prompting, components at batch 1 and per batch size (mean s / video)", "",
          "| corpus | VLM | window (s) | B | calls / video | frames / video | frame read / processor / forward (s) | total (s) "
          "| peak GPU memory (GiB) | max abs log-odds difference vs B = 1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ck, cn in CORPORA:
        for mk, mn in MODELS:
            for w in WINDOWS:
                d = S["dense"].get(mn, {}).get(cn, {}).get(w)
                if not d:
                    continue
                for B, e in sorted(d["batches"].items()):
                    L.append("| %s | %s | %d | %d | %.1f | %.1f | %.2f / %.2f / %.2f | %.2f | %.1f | %s |" % (
                        cn, mn, w, B, e["calls"], e["frames"], e["load_s"]["mean"], e["proc_s"]["mean"],
                        e["fwd_s"]["mean"], e["total_s"]["mean"], e["peak_mem_gib"],
                        "%.3f" % e["max_abs_logodds_diff_vs_b1"] if "max_abs_logodds_diff_vs_b1" in e else "-"))
                if d["oom_at"]:
                    L.append("| %s | %s | %d | %d | out of GPU memory | | | | | |" % (cn, mn, w, d["oom_at"]))
    L += ["", "Model load time (not in any number above): " + ", ".join("%s %.0f s" % kv for kv in S["load_s"].items())]
    for cn, h in S["halt"].items():
        d = h["vlm"].get("Qwen2.5-VL-7B")
        if d and "p_yes_vs_cache_mean_abs_diff" in d:
            L.append("HALT answers re-computed here vs the cached vLLM answers, %s: mean |P(yes) difference| %.3f, same "
                     "side of 0.5 in %.1f%% of calls." % (cn, d["p_yes_vs_cache_mean_abs_diff"],
                                                         100 * d["p_yes_vs_cache_same_side_of_half"]))
    (OUT / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
