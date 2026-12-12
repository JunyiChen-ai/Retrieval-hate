"""W2 attribution: tables of experiments A-D from the result files (transcription only; no metric is computed here
except means / standard deviations over trials and resamples). Writes runs/20261212_halt_revision/w2_attribution/tables.md.

    python experiments/20261212_halt_revision/w2_attribution/summarize.py"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "runs/20261212_halt_revision/w2_attribution"
M1 = ROOT / "runs/20261212_halt_revision/m1/stage_a"
KS = ("1", "2", "4", "8", "16", "32", "64", "full")
METS = ("pooled_ap", "pooled_roc", "within_roc")
CORPORA = ("hatemm", "hateclipseg", "dehate")
NAME = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
ARMS = ("A1", "A2", "A3", "A4", "A5")
ARM_LABEL = {"real": "real answers (base)", "kish": "real answers, `kish:0.5`", "nowave": "real answers, w/o wave",
             "A1": "A1 permuted across videos", "A2": "A2 sampled from the table", "A3": "A3 permuted inside video",
             "A4": "A4 = A1, state 1 from state 0", "A5": "A5 = A1 within prior tercile"}
out = []


def P(*a):
    out.append(" ".join(str(x) for x in a))


def load(c):
    """{(tag group, variant): [result of the 3 trials, seed order]}"""
    rows = {}
    for f in sorted((R / "replay" / c).glob("*__*.json")):
        r = json.loads(f.read_text())
        for tag in r["tags"]:
            rows.setdefault((tag[0], r["variant"]), {})[int(tag[1:])] = r
    return {k: [v[s] for s in sorted(v)] for k, v in rows.items()}


def get(r, K, sp, path):
    x = r["budgets"][K][sp]
    for p in path.split(".", 1):
        x = None if x is None else x.get(p)
    return np.nan if x is None else x


def mean3(rs, K, sp, path):
    return float(np.mean([get(r, K, sp, path) for r in rs]))


def arm_stats(rows, g, arm, K, sp, path):
    """Mean and sd (n - 1) over the resamples of the 3-trial mean."""
    v = [mean3(rows[(g, f"{arm}_r{i}")], K, sp, path) for i in range(5) if (g, f"{arm}_r{i}") in rows
         and len(rows[(g, f"{arm}_r{i}")]) == 3]
    return (np.nan, np.nan, 0) if not v else (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))


def cell(rows, g, var, K, sp="test"):
    if var in ARMS:
        return " / ".join(f"{100 * arm_stats(rows, g, var, K, sp, m)[0]:.1f}" for m in METS)
    return " / ".join(f"{100 * mean3(rows[(g, var)], K, sp, m):.1f}" for m in METS)


ALL = {c: load(c) for c in CORPORA}

# ---------------------------------------------------------------- reproduction of m1
P("# W2 attribution tables\n")
P("Source: `runs/20261212_halt_revision/w2_attribution/replay/<corpus>/*.json`, `answer_dists/<corpus>.json`. "
  "3-trial means; resampled arms: mean over 5 resamples of the 3-trial mean. AP / ROC / W-AUC from the unified "
  "evaluator; everything else is diagnostic (numpy).\n")
P("## 0. Reproduction of m1 (largest absolute difference over trials, budgets, splits, AP / ROC / W-AUC)\n")
P("| corpus | variant | files compared | largest abs. difference | where |")
P("|---|---|---|---|---|")
for c in CORPORA:
    for var, mvar in (("real", "base"), ("kish", "kish:0.5")):
        worst, where, n = 0.0, "", 0
        for f in sorted((R / "replay" / c).glob(f"*__{var}.json")):
            mf = M1 / c / f.name.replace(f"__{var}", f"__{mvar}")
            if not mf.exists():
                continue
            n += 1
            a, b = json.loads(f.read_text()), json.loads(mf.read_text())
            for K in KS:
                for sp in ("test", "val"):
                    for m in METS:
                        d = abs(a["budgets"][K][sp][m] - b["budgets"][K][sp][m])
                        if d > worst:
                            worst, where = d, f"{f.name.split('__')[0]} K={K} {sp} {m}"
        P(f"| {NAME[c]} | {var} vs m1 `{mvar}` | {n} | {worst:.2e} | {where} |")

# ---------------------------------------------------------------- A
P("\n## A. Correlation removal: curves (test, AP / ROC / W-AUC, %)\n")
for c in CORPORA:
    rows = ALL[c]
    for g in ("O", "V"):
        P(f"\n### {NAME[c]}, {g} trials, test\n")
        P("| answers | " + " | ".join(f"K={k}" for k in KS) + " |")
        P("|---|" + "---|" * len(KS))
        for var in ("real", "kish", "nowave") + ARMS:
            if var in ARMS and arm_stats(rows, g, var, "8", "test", "pooled_ap")[2] == 0:
                continue
            if var not in ARMS and ((g, var) not in rows or len(rows[(g, var)]) != 3):
                continue
            P(f"| {ARM_LABEL[var]} | " + " | ".join(cell(rows, g, var, K) for K in KS) + " |")

P("\n## A. Change from K = 8 to the full tree (test; points; arms: mean ± sd over 5 resamples)\n")
P("| corpus | trials | answers | AP K=8 | AP full | ΔAP | W-AUC K=8 | W-AUC full | ΔW-AUC | ROC K=8 | ROC full | ΔROC | best AP at K |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for c in CORPORA:
    rows = ALL[c]
    for g in ("O", "V"):
        for var in ("real", "kish", "nowave") + ARMS:
            cells = []
            ok = True
            for m in ("pooled_ap", "within_roc", "pooled_roc"):
                if var in ARMS:
                    v8 = [mean3(rows[(g, f"{var}_r{i}")], "8", "test", m) for i in range(5) if (g, f"{var}_r{i}") in rows
                          and len(rows[(g, f"{var}_r{i}")]) == 3]
                    vf = [mean3(rows[(g, f"{var}_r{i}")], "full", "test", m) for i in range(5) if (g, f"{var}_r{i}") in rows
                          and len(rows[(g, f"{var}_r{i}")]) == 3]
                    if len(v8) < 2:
                        ok = False
                        break
                    d = np.array(vf) - np.array(v8)
                    cells += [f"{100 * np.mean(v8):.1f} ± {100 * np.std(v8, ddof=1):.1f}",
                              f"{100 * np.mean(vf):.1f} ± {100 * np.std(vf, ddof=1):.1f}",
                              f"{100 * d.mean():+.1f} ± {100 * d.std(ddof=1):.1f}"]
                else:
                    if (g, var) not in rows or len(rows[(g, var)]) != 3:
                        ok = False
                        break
                    v8, vf = mean3(rows[(g, var)], "8", "test", m), mean3(rows[(g, var)], "full", "test", m)
                    cells += [f"{100 * v8:.1f}", f"{100 * vf:.1f}", f"{100 * (vf - v8):+.1f}"]
            if not ok:
                continue
            if var in ARMS:
                aps = [arm_stats(rows, g, var, K, "test", "pooled_ap")[0] for K in KS]
            else:
                aps = [mean3(rows[(g, var)], K, "test", "pooled_ap") for K in KS]
            P(f"| {NAME[c]} | {g} | {ARM_LABEL[var]} | " + " | ".join(cells) + f" | {KS[int(np.argmax(aps))]} |")

P("\n## A. Resampling bookkeeping (test split, first O trial, resample 0)\n")
P("| corpus | arm | answered nodes | share of answers changed | other |")
P("|---|---|---|---|---|")
for c in CORPORA:
    for arm in ARMS:
        k = ("O", f"{arm}_r0")
        if k in ALL[c]:
            i = ALL[c][k][0]["resample"]
            other = ", ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in i.items()
                              if a not in ("n_nodes", "share_level_changed"))
            P(f"| {NAME[c]} | {arm} | {i['n_nodes']} | {i['share_level_changed']:.3f} | {other} |")

P("\n## A. Residual correlation among the asked answers at the full tree (test, O trials; residual against the "
  "stratum mean; nested / parent-child / disjoint pairs)\n")
P("| corpus | " + " | ".join(ARM_LABEL[v] for v in ("real",) + ARMS) + " |")
P("|---|" + "---|" * 6)
for c in CORPORA:
    rows = ALL[c]
    cs = []
    for var in ("real",) + ARMS:
        vs = []
        for t in ("nested", "parent_child", "disjoint"):
            vs.append(arm_stats(rows, "O", var, "full", "test", f"asked.r_emp_{t}")[0] if var in ARMS
                      else mean3(rows[("O", var)], "full", "test", f"asked.r_emp_{t}"))
        cs.append(" / ".join(f"{x:.2f}" for x in vs))
    P(f"| {NAME[c]} | " + " | ".join(cs) + " |")

# ---------------------------------------------------------------- B
P("\n## B. Calibration by budget (diagnostic)\n")
P("sec = per-second posterior against the per-second labels; vid = P(G = 1 | answers) against the video label. "
  "ECE ×100 (15 bins), NLL, Brier ×100, slope = logistic recalibration slope (1 = calibrated, below 1 = too extreme). "
  "p+ / p−h / p−n = mean posterior of hateful seconds / clean seconds of hateful videos / seconds of normal videos.\n")
for c in CORPORA:
    rows = ALL[c]
    for g in ("O", "V"):
        for sp in ("test", "val"):
            for var in ("real", "kish"):
                if (g, var) not in rows or len(rows[(g, var)]) != 3:
                    continue
                rs = rows[(g, var)]
                P(f"\n### {NAME[c]}, {g} trials, {sp}, {'base' if var == 'real' else 'kish:0.5'}\n")
                P("| K | AP / ROC / W-AUC | sec ECE | sec NLL | sec Brier | sec slope | vid ECE | vid NLL | vid Brier | vid slope | p+ | p−h | p−n | P(G) hateful | P(G) normal | share sec p≥.9 (pos. rate) |")
                P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
                for K in KS:
                    f = lambda p, s=1.0, d=3: f"{s * mean3(rs, K, sp, p):.{d}f}"   # noqa: E731
                    P(f"| {K} | " + " / ".join(f"{100 * mean3(rs, K, sp, m):.1f}" for m in METS)
                      + f" | {f('calib_second.ece', 100, 1)} | {f('calib_second.nll')} | {f('calib_second.brier', 100, 1)}"
                      f" | {f('calib_second.slope', 1, 2)} | {f('calib_video.ece', 100, 1)} | {f('calib_video.nll')}"
                      f" | {f('calib_video.brier', 100, 1)} | {f('calib_video.slope', 1, 2)} | {f('mean_p_pos_seconds')}"
                      f" | {f('mean_p_clean_seconds_hateful_videos')} | {f('mean_p_seconds_normal_videos')}"
                      f" | {f('mean_pG_pos')} | {f('mean_pG_neg')}"
                      f" | {f('calib_second.share_p_ge_0.9')} ({f('calib_second.pos_rate_p_ge_0.9', 1, 2)}) |")

P("\n## B. Budget with the lowest value (test and validation, 3-trial means)\n")
P("| corpus | trials | split | inference | sec NLL min at K | sec ECE min at K | sec Brier min at K | vid NLL min at K | sec NLL K=8 → full | sec ECE K=8 → full | sec slope K=8 → full |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for c in CORPORA:
    rows = ALL[c]
    for g in ("O", "V"):
        for sp in ("test", "val"):
            for var in ("real", "kish"):
                if (g, var) not in rows or len(rows[(g, var)]) != 3:
                    continue
                rs = rows[(g, var)]
                am = lambda p: KS[int(np.argmin([mean3(rs, K, sp, p) for K in KS]))]   # noqa: E731
                P(f"| {NAME[c]} | {g} | {sp} | {'base' if var == 'real' else 'kish:0.5'} | {am('calib_second.nll')} | "
                  f"{am('calib_second.ece')} | {am('calib_second.brier')} | {am('calib_video.nll')} | "
                  f"{mean3(rs, '8', sp, 'calib_second.nll'):.3f} → {mean3(rs, 'full', sp, 'calib_second.nll'):.3f} | "
                  f"{100 * mean3(rs, '8', sp, 'calib_second.ece'):.1f} → {100 * mean3(rs, 'full', sp, 'calib_second.ece'):.1f} | "
                  f"{mean3(rs, '8', sp, 'calib_second.slope'):.2f} → {mean3(rs, 'full', sp, 'calib_second.slope'):.2f} |")

# ---------------------------------------------------------------- C
P("\n## C. Cached answers by true node state\n")
P("state 0 = node of a non-hateful video, 1 = clean node of a hateful video, 2 = node with a hateful second. "
  "mean level (0–7) and mean P(Yes); JSD in bits between level histograms; AUC = P(answer of the second group > "
  "answer of the first), on raw P(Yes), over nodes and over per-video means.\n")
D = {c: json.loads((R / "answer_dists" / f"{c}.json").read_text()) for c in CORPORA
     if (R / "answer_dists" / f"{c}.json").exists()}
for c, d in D.items():
    for sp in ("val", "test"):
        P(f"\n### {NAME[c]}, {sp}\n")
        P("| length | n 0 / 1 / 2 | mean level 0 / 1 / 2 | mean P(Yes) 0 / 1 / 2 | JSD 0–1 | JSD 1–2 | JSD 0–2 | AUC 0→1 (video means) | AUC 1→2 (video means) | AUC 0→2 | table: mean level no-hate / hate row | table mean LLR (hate vs no-hate, nats) on state 0 / 1 / 2 | table AUC |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for b in list(d["len_bins"]) + ["all"]:
            e = d["splits"][sp]["by_len"][b]
            if not all(f"state{s}" in e for s in (0, 1, 2)):
                continue
            tabs = [t["splits"][sp][b] for t in d["tables"].values() if "O" in "".join(x[0] for x in t["tags"])]
            tm = lambda s, k: np.mean([t[f"state{s}"][k] for t in tabs if f"state{s}" in t])   # noqa: E731
            pr = lambda n, k: "–" if n not in e or e[n][k] is None else f"{e[n][k]:.3f}"      # noqa: E731
            P(f"| {b} | " + " / ".join(str(e[f"state{s}"]["n"]) for s in (0, 1, 2)) + " | "
              + " / ".join(f"{e[f'state{s}']['mean_level']:.2f}" for s in (0, 1, 2)) + " | "
              + " / ".join(f"{e[f'state{s}']['mean_p']:.3f}" for s in (0, 1, 2)) + " | "
              + f"{pr('state0_vs_state1', 'jsd_bits_levels')} | {pr('state1_vs_state2', 'jsd_bits_levels')} | "
              f"{pr('state0_vs_state2', 'jsd_bits_levels')} | {pr('state0_vs_state1', 'auc_p')} "
              f"({pr('state0_vs_state1', 'auc_p_video_means')}) | {pr('state1_vs_state2', 'auc_p')} "
              f"({pr('state1_vs_state2', 'auc_p_video_means')}) | {pr('state0_vs_state2', 'auc_p')} | "
              f"{tm(0, 'mean_level_table'):.2f} / {tm(2, 'mean_level_table'):.2f} | "
              + " / ".join(f"{tm(s, 'mean_llr_2_vs_0_nats'):+.2f}" for s in (0, 1, 2))
              + f" | {np.mean([t['table_auc_hate_vs_nohate'] for t in tabs if 'table_auc_hate_vs_nohate' in t]):.3f} |")
    P(f"\n### {NAME[c]}: level histograms (%, levels 0–7), all lengths\n")
    P("| split | group | n | " + " | ".join(str(i) for i in range(8)) + " |")
    P("|---|---|---|" + "---|" * 8)
    for sp in ("train", "val", "test"):
        e = d["splits"][sp]["by_len"]["all"]
        for nm in ("state0", "state1", "state2", "pos_root", "pos_other"):
            if nm in e:
                h = np.array(e[nm]["hist"], dtype=float)
                P(f"| {sp} | {nm} | {e[nm]['n']} | " + " | ".join(f"{100 * x / h.sum():.0f}" for x in h) + " |")
    P(f"\n### {NAME[c]}: state-2 answers by hateful fraction of the node, state-1 answers by distance to the nearest "
      "hateful second, share of level variance between videos (all lengths)\n")
    P("| split | state 2 mean level by fraction (0,.25] / (.25,.5] / (.5,.75] / (.75,1] (n) | Spearman fraction–P(Yes) | state 1 mean level at distance <8 s / 8–31 s / ≥32 s (n) | ICC state 0 / 1 / 2 |")
    P("|---|---|---|---|---|")
    for sp in ("val", "test"):
        e = d["splits"][sp]["by_len"]["all"]
        fr = " / ".join("–" if x["mean_level"] is None else f"{x['mean_level']:.2f} ({x['n']})"
                        for x in e["state2_by_hateful_fraction"].values())
        ds = " / ".join("–" if x["mean_level"] is None else f"{x['mean_level']:.2f} ({x['n']})"
                        for x in e["state1_by_distance_to_hate"].values())
        ic = d["splits"][sp]["icc_level_within_video"]
        P(f"| {sp} | {fr} | {e.get('state2_spearman_fraction_p', float('nan')):.2f} | {ds} | "
          + " / ".join("–" if ic.get(f"state{s}") is None else f"{ic[f'state{s}']:.2f}" for s in (0, 1, 2)) + " |")

# ---------------------------------------------------------------- D
P("\n## D. Wave plan vs pure greedy (test)\n")
P("cover = mean number of asked nodes covering a second; ≥2 = share of seconds covered at least twice; covered = "
  "share of seconds covered at least once; nested = share of asked pairs that are nested. r = correlation of answer "
  "residuals over pairs of asked nodes of one video (nested / parent–child / disjoint): tab = residual against the "
  "answer table's expected level given the true state, emp = against the stratum mean (state × length).\n")
for c in CORPORA:
    rows = ALL[c]
    for g in ("O", "V"):
        if (g, "nowave") not in rows or len(rows[(g, "nowave")]) != 3:
            continue
        P(f"\n### {NAME[c]}, {g} trials\n")
        P("| K | plan | AP / ROC / W-AUC | mean calls | cover | ≥2 | covered | nested | r tab nested / parent–child / disjoint | r emp nested / parent–child / disjoint |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for K in ("4", "8", "16", "32", "64", "full"):
            for var, nm in (("real", "wave"), ("nowave", "greedy")):
                rs = rows[(g, var)]
                f = lambda p, d=2: f"{mean3(rs, K, 'test', 'asked.' + p):.{d}f}"   # noqa: E731
                P(f"| {K} | {nm} | " + " / ".join(f"{100 * mean3(rs, K, 'test', m):.1f}" for m in METS)
                  + f" | {f('mean_calls')} | {f('cover_mean')} | {f('share_seconds_covered_twice')} | "
                  f"{f('share_seconds_covered')} | {f('share_pairs_nested')} | "
                  + " / ".join(f(f"r_tab_{t}") for t in ("nested", "parent_child", "disjoint")) + " | "
                  + " / ".join(f(f"r_emp_{t}") for t in ("nested", "parent_child", "disjoint")) + " |")

(R / "tables.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
