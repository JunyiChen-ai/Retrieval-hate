"""Markdown tables of the Phase 1 diagnosis: diag/<corpus>.json (diagnose.py), the probe records
(<trial>__halt_probe.rec.npz, replay.py) and the oracle rows (replay.py, O trials).

    python experiments/20261212_halt_revision/adaptive_policy/summarize_diag.py
Output: runs/20261212_halt_revision/adaptive_policy/tables_diag.md (3-seed means on the O trials, test, K = 8)."""
from __future__ import annotations

import json

import numpy as np

import ap_common as A
from ap_common import C
import policies as P
from summarize import NAMES, fmt, load, values

POL = ("halt", "oneshot", "uniform")
ORACLES = ("uniform", "oneshot", "halt", "oracle_state", "oracle_state_wave", "oracle_state_emp", "oracle_part",
           "oracle_ll", "oracle_ll_wave", "oracle_auc")


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def main():
    L = []
    D = {c: json.loads((A.OUT / "diag" / f"{c}.json").read_text()) for c in C.CORPORA
         if (A.OUT / "diag" / f"{c}.json").exists()}
    L += ["**Corpora (test)**\n", "| corpus | videos | hateful | length mean / median (s) | hateful fraction of hateful "
          "videos mean / median |", "|---|---|---|---|---|"]
    for c, d in D.items():
        L.append(f"| {NAMES[c]} | {d['n_videos']} | {d['n_hateful']} | {d['video_length']['mean']:.0f} / "
                 f"{d['video_length']['median']:.0f} | {d['hateful_fraction_in_hateful_videos']['mean']:.2f} / "
                 f"{d['hateful_fraction_in_hateful_videos']['median']:.2f} |")
    L += ["\n**A. Questions asked at K = 8** (mean over videos, then seeds). coverage = share of the video's seconds "
          "inside at least one asked node; repeat = asked nodes per covered second; nested = share of asked nodes that "
          "contain or lie inside another asked node; finest = mean over seconds of (length of the shortest asked node "
          "covering the second) / T, 1 for uncovered seconds\n",
          "| corpus | videos | policy | calls | node length (s) | length / T | coverage | repeat | nested | finest | "
          "asks the whole video |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, d in D.items():
        for g in ("hateful", "non_hateful"):
            for p in POL:
                s = d["mean"]["A"][p][g]
                L.append(f"| {NAMES[c]} | {g.replace('_', '-')} | {p} | {s['n']:.2f} | {s['len']:.1f} | "
                         f"{s['rel_len']:.2f} | {s['coverage']:.2f} | {s['cover_count_covered']:.2f} | "
                         f"{s['nested_share']:.2f} | {s['finest_rel']:.2f} | {s['root']:.2f} |")
    L += ["\n**B. Per-video AUC of hateful videos (x100) by tercile, K = 8** (diagnostic group means of the "
          "evaluator's per-video AUC)\n", "| corpus | grouping | tercile (mean value) | n | prior | Uniform | One-shot |"
          " HALT | HALT - Uniform |", "|---|---|---|---|---|---|---|---|---|"]
    for c, d in D.items():
        for key, lab in (("by_length", "video length (s)"), ("by_hateful_fraction", "hateful fraction")):
            for g in d["mean"]["B"][key]["groups"]:
                L.append(f"| {NAMES[c]} | {lab} | {g['mean_value']:.2f} | {g['n']:.0f} | {100 * g['prior']:.1f} | "
                         f"{100 * g['uniform']:.1f} | {100 * g['oneshot']:.1f} | {100 * g['halt']:.1f} | "
                         f"{100 * (g['halt'] - g['uniform']):+.1f} |")
    L += ["\n**B2. Evaluator metrics on length terciles of all test videos, K = 8** (AP / ROC / W-AUC x100)\n",
          "| corpus | tercile | n (hateful) | Uniform | One-shot | HALT |", "|---|---|---|---|---|---|"]
    for c, d in D.items():
        for i, g in enumerate(d["mean"]["B"]["pooled_by_length"]["groups"]):
            L.append(f"| {NAMES[c]} | {i + 1} | {g['n']:.0f} ({g['n_hateful']:.0f}) | " + " | ".join(
                fmt([100 * g[p][m] for m in C.METS]) for p in ("uniform", "oneshot", "halt")) + " |")
    L += ["\n**C. HALT against One-shot, first 8 questions**\n",
          "| corpus | share of videos whose question differs at step 1..8 | set overlap | videos with a different set "
          "| on those: HALT AP / ROC / W | One-shot AP / ROC / W | per-video AUC: HALT better / One-shot better | "
          "abs(P(G) - label): HALT better |", "|---|---|---|---|---|---|---|---|"]
    for c, d in D.items():
        o = d["mean"]["C"]["oneshot"]
        L.append(f"| {NAMES[c]} | " + " ".join(f"{x:.2f}" for x in o["differ_share_by_step"]) +
                 f" | {o['mean_set_overlap']:.2f} | {o['n_different_set']:.0f} of {d['n_videos']} | " +
                 fmt([100 * o["different_set_halt"][m] for m in C.METS]) + " | " +
                 fmt([100 * o["different_set_oneshot"][m] for m in C.METS]) +
                 f" | {o['different_set_auc_halt_better_share']:.2f} / {o['different_set_auc_other_better_share']:.2f}"
                 f" | {o['different_set_pG_halt_better_share']:.2f} |")
    L += ["\n**D1. Cached answers against the labels, all queryable nodes of the test videos** (level = answer bin "
          "0..7). z = the node contains a hateful second\n",
          "| corpus | node length (s) | nodes | share z = 1 in hateful videos | mean level: non-hateful video / hateful "
          "video z = 0 / z = 1 | AUC level -> video label | AUC level -> z, within hateful video (videos) | level "
          "variance between videos (all / hateful videos) |", "|---|---|---|---|---|---|---|---|"]
    for c, d in D.items():
        for k, b in d["D1"]["by_length"].items():
            L.append(f"| {NAMES[c]} | {k} | {b['n']} | {f(b['share_z1_in_pos_videos'])} | "
                     f"{f(b['mean_level_neg_video'])} / {f(b['mean_level_pos_z0'])} / {f(b['mean_level_pos_z1'])} | "
                     f"{f(b['auc_level_for_video_label'])} | {f(b['auc_level_for_z_within_video'])} "
                     f"({b['n_videos_within']}) | {f(b['between_video_variance_share'])} / "
                     f"{f(b.get('between_video_variance_share_pos_videos'))} |")
    L += ["\n**D2. Answer model of the checkpoints (mean level per state at node length 16 s) and movement per "
          "answer on HALT's trajectory**\n",
          "| corpus | states in the table | model mean level s = 0 / 1 / 2 | abs change of logit P(G) per answer, "
          "steps 1..8 | abs change of logit r_t inside / outside the asked node | fitted prior weight c |",
          "|---|---|---|---|---|---|"]
    for c, d in D.items():
        m = d["mean"]["D2"]
        L.append(f"| {NAMES[c]} | {m['answer_model_n_state']:.0f} | " + " / ".join(
            f"{x:.2f}" for x in m["answer_model"]["mean_level"][2]) + " | " + " ".join(
            f"{x:.2f}" for x in m["abs_dlogit_pG_by_step"]) +
            f" | {np.mean(m['abs_dlogit_r_inside_by_step']):.2f} / {np.mean(m['abs_dlogit_r_outside_by_step']):.2f}"
            f" | {m['prior_weight_abc'][2]:.3f} |")
    L += ["\n**E. HALT's score of the chosen question: share that comes from the seconds outside the node (video-state "
          "term), by P(G = 1) before the question**\n",
          "| corpus | P(G) range | steps | outside share | node length / T | I(o; G) (nats) | I(o; z_n given G = 1) |",
          "|---|---|---|---|---|---|---|"]
    for c, d in D.items():
        for b in d["mean"]["E"]["by_pG"]:
            L.append(f"| {NAMES[c]} | {b['pG'][0]:.1f}-{min(b['pG'][1], 1):.1f} | {b['n']:.0f} | "
                     f"{b['outside_share']:.2f} | {b['rel_len']:.2f} | {b['I_G']:.3f} | {b['I_z']:.3f} |")
    # ---- probe
    col = {c: i for i, c in enumerate(P.PROBE_COLS)}
    L += ["\n**F1. Probe on HALT's trajectory (O trials, 8 steps): realised gain of every candidate's cached answer "
          "in label log-likelihood (nats per video, sum over seconds) and in per-video AUC**\n",
          "| corpus | videos | Spearman(HALT score, realised gain) | gain of HALT's choice | mean gain over candidates |"
          " best candidate | share of candidates with positive gain | AUC change: HALT's choice / mean / best |",
          "|---|---|---|---|---|---|---|---|"]
    for c in C.CORPORA:
        ts = A.trial_sets(c)
        acc = {}
        for s in C.SEEDS:
            fp = A.OUT / c / f"{A.trial_name(ts['O'][s])}__halt_probe.rec.npz"
            if not fp.exists():
                acc = None
                break
            R = np.load(fp)["rows"]
            for lab, sel in (("hateful", R[:, col["label"]] == 1), ("non-hateful", R[:, col["label"]] == 0)):
                X = R[sel]
                acc.setdefault(lab, []).append([np.nanmean(X[:, col[k]]) for k in (
                    "spearman", "gain_chosen", "gain_mean", "gain_best", "share_helping", "dauc_chosen", "dauc_mean",
                    "dauc_best")])
        if acc is None:
            continue
        for lab, rows in acc.items():
            m = np.mean(rows, axis=0)
            L.append(f"| {NAMES[c]} | {lab} | {m[0]:.2f} | {m[1]:+.2f} | {m[2]:+.2f} | {m[3]:+.2f} | {m[4]:.2f} | "
                     + ("-" if lab != "hateful" else f"{100 * m[5]:+.1f} / {100 * m[6]:+.1f} / {100 * m[7]:+.1f}")
                     + " |")
    L += ["\n**F2. Oracle references, O trials** (AP / ROC / W-AUC x100, 3-seed mean; all read labels)\n",
          "| corpus | policy | K = 4 | K = 8 | K = 16 | calls at K = 8 |", "|---|---|---|---|---|---|"]
    for c in C.CORPORA:
        ts = A.trial_sets(c)
        for p in ORACLES:
            if any(load(c, ts["O"][s], p) is None for s in C.SEEDS):
                continue
            cells = []
            for K in A.KS:
                v, cl = values(c, p, ts["O"], K)
                cells.append("-" if v is None else fmt(v.mean(0)))
            L.append(f"| {NAMES[c]} | {p} | " + " | ".join(cells) + f" | {values(c, p, ts['O'], 8)[1]:.2f} |")
    text = "\n".join(L) + "\n"
    (A.OUT / "tables_diag.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
