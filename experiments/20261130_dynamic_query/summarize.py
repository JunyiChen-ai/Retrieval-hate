"""Summarize the 180-checkpoint replay of chain-calibrated Frame-Level EIG + disjoint-wave selection
(cpolicy order='frame_eig_chain', plan='wave') against fixed d=0, fixed d=3, revision 7 (validated d),
and the prior vpolicy.py rule, checking acceptance criteria A1-A4 across S / O / A readings.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METS = ("pooled_ap", "pooled_roc", "within_roc")
SEEDS = (234, 2025, 3407)
BUDGETS = ("1", "2", "4", "8", "16", "32")
CORPORA = ("hatemm", "hateclipseg", "dehate")


def fmt3(v):
    return "%.3f / %.3f / %.3f" % (v[0], v[1], v[2])


def fmtd(v):
    return "%+.3f / %+.3f / %+.3f" % (v[0], v[1], v[2])


def load_corpus(corpus):
    rdir = ROOT / "runs/20261130_dynamic_query/replay" / corpus
    r7sum = json.load(open(ROOT / f"runs/20261110_prior_weight/search_first_level/summary_{corpus}.json"))
    pvsum = json.load(open(ROOT / f"runs/20261130_per_video_depth/summary_{corpus}.json"))

    # Load all 60 trials
    by_seed = {}
    for s in SEEDS:
        by_seed[s] = {}
        for k in range(20):
            p = rdir / f"seed{s}" / f"trial{k}.json"
            assert p.exists(), f"missing {p}"
            by_seed[s][k] = json.load(open(p))

    out = {"corpus": corpus, "budgets": {}}
    for B in BUDGETS:
        # S: r7's test-selected trial per seed (at budget 8)
        s_rows = []
        o_rows = []
        o_trials = {}
        a_rows = []
        v_rows = []
        depths = []
        calls = []
        for s in SEEDS:
            t_r7 = int(r7sum["test_selected"]["trials"][f"seed{s}"])
            m_s = [by_seed[s][t_r7]["budgets"][B]["test"][k] for k in METS]
            s_rows.append(m_s)

            # O: own best trial per seed by (test AP + test ROC) / 2
            best_k = max(range(20), key=lambda k: 0.5 * (
                by_seed[s][k]["budgets"][B]["test"]["pooled_ap"] +
                by_seed[s][k]["budgets"][B]["test"]["pooled_roc"]))
            o_trials[f"seed{s}"] = best_k
            o_rows.append([by_seed[s][best_k]["budgets"][B]["test"][k] for k in METS])

            # V: validation-selected trial per seed by (val AP + val ROC) / 2
            val_k = max(range(20), key=lambda k: 0.5 * (
                by_seed[s][k]["budgets"][B]["val"]["pooled_ap"] +
                by_seed[s][k]["budgets"][B]["val"]["pooled_roc"]))
            v_rows.append([by_seed[s][val_k]["budgets"][B]["test"][k] for k in METS])

            for k in range(20):
                bdata = by_seed[s][k]["budgets"][B]
                a_rows.append([bdata["test"][m] for m in METS])
                depths.append(bdata["test_mean_depth"])
                calls.append(bdata["test_mean_calls"])

        out["budgets"][B] = {
            "S": np.mean(s_rows, axis=0).tolist(),
            "S_std": np.std(s_rows, axis=0, ddof=0).tolist(),
            "O": np.mean(o_rows, axis=0).tolist(),
            "O_std": np.std(o_rows, axis=0, ddof=0).tolist(),
            "O_trials": o_trials,
            "V": np.mean(v_rows, axis=0).tolist(),
            "A": np.mean(a_rows, axis=0).tolist(),
            "mean_depth": float(np.mean(depths)),
            "mean_calls": float(np.mean(calls)),
            "ref": pvsum["budgets"][B],
        }

    # A3: per-video depth distribution on the 3 S-trials at budget 8
    a3 = {"all_depths": [], "first_depth": [], "by_len": {}, "by_pG": {}}
    d8_all, T_all, pG_all, y_all = [], [], [], []
    for s in SEEDS:
        t_r7 = int(r7sum["test_selected"]["trials"][f"seed{s}"])
        z = np.load(rdir / f"seed{s}" / f"trial{t_r7}.npz")
        d8_all.append(z["test_d8"])
        T_all.append(z["test_T"])
        pG_all.append(z["test_pG0"])
        y_all.append(z["test_label"])
    d8 = np.concatenate(d8_all, axis=0)
    T = np.concatenate(T_all, axis=0)
    pG = np.concatenate(pG_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    valid = d8 >= 0
    mean_d_per_vid = np.array([d8[i, valid[i]].mean() if valid[i].any() else np.nan for i in range(len(T))])
    a3["first_depth_hist"] = {int(d): float((d8[:, 0] == d).mean()) for d in sorted(set(d8[:, 0].tolist())) if d >= 0}
    a3["mean_depth_quantiles"] = [float(np.nanpercentile(mean_d_per_vid, q)) for q in (10, 25, 50, 75, 90)]
    for lo, hi in [(0, 32), (32, 64), (64, 128), (128, 256), (256, 9999)]:
        m = (T >= lo) & (T < hi)
        if m.any():
            a3["by_len"][f"{lo}-{hi}s"] = {"n": int(m.sum()), "mean_depth": float(np.nanmean(mean_d_per_vid[m])),
                                           "first_depth": float(np.mean(d8[m, 0]))}
    for name, m in [("pG<0.1", pG < 0.1), ("0.1<=pG<0.5", (pG >= 0.1) & (pG < 0.5)),
                    ("0.5<=pG<0.9", (pG >= 0.5) & (pG < 0.9)), ("pG>=0.9", pG >= 0.9)]:
        if m.any():
            a3["by_pG"][name] = {"n": int(m.sum()), "pos_rate": float(y[m].mean()),
                                 "mean_depth": float(np.nanmean(mean_d_per_vid[m])),
                                 "first_depth": float(np.mean(d8[m, 0]))}
    out["a3"] = a3
    return out


def main():
    all_c = {c: load_corpus(c) for c in CORPORA}
    pv_all = json.load(open(ROOT / "runs/20261130_per_video_depth/summary_all.json"))

    print("=== 8 CALLS COMPARISON (AP / ROC / within) ===")
    for mode in ("S", "O", "A"):
        print(f"\n--- Reading {mode} ---")
        dyn_means = []
        for c in CORPORA:
            b8 = all_c[c]["budgets"]["8"]
            dyn = np.array(b8[mode])
            r7 = np.array(b8["ref"]["validated"][mode])
            f0 = np.array(b8["ref"]["fixed0"][mode])
            f3 = np.array(b8["ref"]["fixedD"][mode])
            rl = np.array(b8["ref"]["rule"][mode])
            dyn_means.append(dyn)
            print(f"  {c:12s} | dyn {fmt3(dyn)} | r7 {fmt3(r7)} (diff {fmtd(dyn - r7)}) | "
                  f"d=0 {fmt3(f0)} | d=3 {fmt3(f3)} | vpolicy {fmt3(rl)}")
        dm = np.mean(dyn_means, axis=0)
        r7m = np.array(pv_all["three_corpus_means_8_calls"]["validated"][mode])
        f0m = np.array(pv_all["three_corpus_means_8_calls"]["fixed0"][mode])
        f3m = np.array(pv_all["three_corpus_means_8_calls"]["fixedD"][mode])
        rlm = np.array(pv_all["three_corpus_means_8_calls"]["rule"][mode])
        print(f"  {'3-CORP MEAN':12s} | dyn {fmt3(dm)} | r7 {fmt3(r7m)} (diff {fmtd(dm - r7m)}) | "
              f"d=0 {fmt3(f0m)} | d=3 {fmt3(f3m)} | vpolicy {fmt3(rlm)}")

        # Check A1 & A2
        a1_mean = (dm[0] > max(f0m[0], f3m[0])) and (dm[1] > max(f0m[1], f3m[1]))
        a1_each = all(
            all_c[c]["budgets"]["8"][mode][0] >= max(
                all_c[c]["budgets"]["8"]["ref"]["fixed0"][mode][0],
                all_c[c]["budgets"]["8"]["ref"]["fixedD"][mode][0]) - 0.005
            for c in CORPORA)
        a2 = all(
            all_c[c]["budgets"]["8"][mode][0] >= all_c[c]["budgets"]["8"]["ref"]["validated"][mode][0] - 0.005 and
            all_c[c]["budgets"]["8"][mode][1] >= all_c[c]["budgets"]["8"]["ref"]["validated"][mode][1] - 0.005
            for c in CORPORA)
        print(f"  Checks ({mode}): A1_mean={a1_mean} A1_each={a1_each} A2={a2}")

    print("\n=== A4: SCALING CURVE (S | O | A, AP / ROC / within) ===")
    for c in CORPORA:
        print(f"\n  {c}:")
        for B in BUDGETS:
            b = all_c[c]["budgets"][B]
            r7 = b["ref"]["validated"]
            print(f"    B={B:2s} | dyn S {fmt3(b['S'])} | O {fmt3(b['O'])} | A {fmt3(b['A'])} (depth {b['mean_depth']:.2f}) "
                  f"|| r7 S {fmt3(r7['S'])} | A {fmt3(r7['A'])}")

    print("\n=== A3: PER-VIDEO DEPTH DISTRIBUTION (8 calls, S trials) ===")
    for c in CORPORA:
        a3 = all_c[c]["a3"]
        print(f"  {c}: quantiles(10/25/50/75/90)={[round(x,2) for x in a3['mean_depth_quantiles']]} "
              f"first_depth={ {k: round(v,2) for k,v in a3['first_depth_hist'].items()} }")
        print(f"    by_pG:  { {k: (v['n'], round(v['mean_depth'],2), round(v['first_depth'],2)) for k,v in a3['by_pG'].items()} }")
        print(f"    by_len: { {k: (v['n'], round(v['mean_depth'],2), round(v['first_depth'],2)) for k,v in a3['by_len'].items()} }")

    od = ROOT / "runs/20261130_dynamic_query"
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.json").write_text(json.dumps(all_c, indent=1) + "\n")


if __name__ == "__main__":
    main()
