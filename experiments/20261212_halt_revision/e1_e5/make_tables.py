"""Markdown tables for README.md from the JSON outputs in runs/20261212_halt_revision/e1_e5/ (transcription only;
nothing is computed here except means over the three corpora for display).
    python experiments/20261212_halt_revision/e1_e5/make_tables.py > <file>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                         # noqa: E402

NAMES = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}


def g(d, *path):
    for p in path:
        if d is None or p not in d:
            return None
        d = d[p]
    return d


def pc(x, nd=1):
    return "—" if x is None else f"{100 * x:.{nd}f}"


def e1():
    m = json.load(open(C.OUT / "e1_metrics.json"))["corpora"]
    names = [r[0] for r in C.TABLE1 + C.SUPP]
    print("### E1 tables (test, %, 3-seed mean for trained rows; source `runs/20261212_halt_revision/e1_e5/"
          "e1_metrics.json`, per-seed values and sd inside)\n")
    print("Rows below the HALT row are dense fixed-window runs that are not Table 1 rows: 8 s / 16 s / 32 s / All / "
          "no-text are rows of the paper's appendix window table; the taxonomy-question prompt is in no table of the "
          "paper.\n")
    for c in C.CORPORA:
        print(f"**{NAMES[c]} — video level** (ROC / AP of one score per video; max, top-k mean with "
              "k = ⌊T/16⌋ + 1, mean) **and positive-only / Oracle-G** (pooled AP / ROC)\n")
        print("| row | frame AP / ROC / W | video max ROC / AP | video top-k ROC / AP | video mean ROC / AP | "
              "pos-only AP / ROC | Oracle-G (Y·s) AP / ROC | Oracle-G (floor) AP / ROC |")
        print("|---|---|---|---|---|---|---|---|")
        for n in names:
            v = m[c].get(n)
            if v is None:
                continue
            x = v["mean"]
            print("| %s | %s / %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s |" % (
                n, pc(x["official"]["ap"]), pc(x["official"]["roc"]), pc(x["official"]["within"]),
                pc(g(x, "video", "max", "roc")), pc(g(x, "video", "max", "ap")),
                pc(g(x, "video", "topk", "roc")), pc(g(x, "video", "topk", "ap")),
                pc(g(x, "video", "mean", "roc")), pc(g(x, "video", "mean", "ap")),
                pc(x["positive_only"]["ap"]), pc(x["positive_only"]["roc"]),
                pc(g(x, "oracle_multiply", "ap")), pc(g(x, "oracle_multiply", "roc")),
                pc(g(x, "oracle_floor", "ap")), pc(g(x, "oracle_floor", "roc"))))
        hv = m[c]["HALT (Ours)"]["mean"]["video"]
        if "pG_K8" in hv:
            print("\nHALT's own video posterior P(G = 1 | o_Q, X) after 8 calls: video ROC %s / AP %s; prior "
                  "P(G = 1 | X) before any call: ROC %s / AP %s (3-seed mean)." % (
                      pc(hv["pG_K8"]["roc"]), pc(hv["pG_K8"]["ap"]), pc(hv["pG_K0"]["roc"]), pc(hv["pG_K0"]["ap"])))
        print(f"\n**{NAMES[c]} — segment mAP@tIoU** (primary protocol: NMS 0.5, inner-mean confidence; last three "
              "columns = Avg mAP under the three sensitivity variants)\n")
        print("| row | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | Avg 0.1:0.5 | Avg, NMS 0.3 | Avg, NMS 0.7 | Avg, OIC |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for n in names:
            v = m[c].get(n)
            if v is None:
                continue
            x = v["mean"]["map"]
            print("| %s | %s | %s | %s | %s | %s | **%s** | %s | %s | %s |" % (
                n, *[pc(x["primary"][k]) for k in ("0.1", "0.2", "0.3", "0.4", "0.5", "avg")],
                pc(x["nms0.3"]["avg"]), pc(x["nms0.7"]["avg"]), pc(x["oic"]["avg"])))
        print()


def e5_boot():
    b = json.load(open(C.OUT / "e5_bootstrap_table1.json"))
    print("### E5 (1) table: paired bootstrap by video, %d resamples (source `runs/20261212_halt_revision/e1_e5/"
          "e5_bootstrap_table1.json`)\n" % b["n_boot"])
    print("HALT 95% intervals (3-seed mean, percentile, %):\n")
    print("| corpus (test videos) | AP | ROC | W-AUC |")
    print("|---|---|---|---|")
    for c in C.CORPORA:
        r = b["corpora"][c]
        print("| %s (%d) | %s" % (NAMES[c], r["n_videos"], " | ".join(
            "%s [%s, %s]; seed sd %s" % (pc(r["halt"][m]["mean"]), pc(r["halt"][m]["ci95"][0]),
                                         pc(r["halt"][m]["ci95"][1]), pc(r["halt"][m]["seed_sd"]))
            for m in C.METS)) + " |")
    print("\nDifference HALT − baseline (%, 95% interval), one-sided p (H1: HALT > baseline) / two-sided p; "
          "`paper p` = the value printed in Table 1:\n")
    print("| corpus | metric | comparator | baseline (seeds) | HALT − baseline [95% CI] | p one-sided | "
          "p two-sided | paper p | single HALT seeds: p one-sided |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in C.CORPORA:
        for m in C.METS:
            for grp, s in b["corpora"][c]["comparisons"][m].items():
                print("| %s | %s | %s | %s %s (%d) | %+.1f [%+.1f, %+.1f] | %.4f | %.4f | %s | %s |" % (
                    NAMES[c], {"ap": "AP", "roc": "ROC", "within": "W-AUC"}[m], grp, s["baseline"], pc(s["b"]),
                    s["baseline_n_seeds"], 100 * s["diff"], 100 * s["diff_ci95"][0], 100 * s["diff_ci95"][1],
                    s["p_one_sided"], s["p_two_sided"],
                    ("%.1e" % s["paper_table1_p"]) if s.get("paper_table1_p") else "—",
                    ", ".join("%.4f" % x["p_one_sided"] for x in s["halt_single_seed_vs_baseline_mean"])))
    print("\nSeed-level t-tests on the same comparisons (probe of where the printed p-values could come from; "
          "n = 3 seeds):\n")
    print("| corpus | metric | baseline | paper p | seed-level tests (p) |")
    print("|---|---|---|---|---|")
    for c in C.CORPORA:
        for m in C.METS:
            s = b["corpora"][c]["comparisons"][m]["best_table1"]
            print("| %s | %s | %s | %s | %s |" % (
                NAMES[c], m, s["baseline"], ("%.1e" % s["paper_table1_p"]) if s.get("paper_table1_p") else "—",
                "; ".join("%s %.1e" % (k, v) for k, v in s["seed_level_ttests"].items())))
    print()


def e5_abl():
    a = json.load(open(C.OUT / "e5_ablation.json"))
    print("### E5 (2) table: ablation paired per-seed differences (source `runs/20261212_halt_revision/e1_e5/"
          "e5_ablation.json`; %%, Δ = Full − Variant, mean ± sd over the 3 seeds (n − 1), per-seed Δ in brackets, "
          "p = one-sided paired bootstrap by video, %d resamples)\n" % a["n_boot"])
    for ref, title in (("vs_paper_full", "Reference = the paper's Full row (HALT, Reading O), same seed id — the "
                                         "difference Table 3 shows"),
                       ("vs_matched_base", "Reference = the run each variant was derived from (revision-6 best trial "
                                           "for the 12 retrained arms; revision-7 test-selected checkpoint for "
                                           "w/o Weight c)")):
        print(f"**{title}**\n")
        print("| variant | " + " | ".join(f"{NAMES[c]} ΔAP | {NAMES[c]} ΔW-AUC" for c in C.CORPORA) + " |")
        print("|---|" + "---|" * 6)
        rows = list(a["corpora"]["hatemm"]["rows"])
        for n in rows:
            cells = []
            for c in C.CORPORA:
                e = a["corpora"][c]["rows"][n].get(ref)
                for m in ("ap", "within"):
                    if e is None:
                        cells.append("—")
                        continue
                    x = e[m]
                    cells.append("%+.1f ± %.1f [%s] p %.4f" % (
                        100 * x["delta_mean"], 100 * x["delta_sd"],
                        ", ".join("%+.1f" % (100 * d) for d in x["delta_per_seed"]), x["boot_p_one_sided"]))
            if all(x == "—" for x in cells):
                continue
            print("| %s | %s |" % (n, " | ".join(cells)))
        print()
    print("Variant values recomputed here against the numbers printed in Table 3 (AP / W-AUC, largest absolute "
          "difference over the three corpora): " + "; ".join(
              "%s %.4f" % (n, max(a["corpora"][c]["rows"][n]["reproduces_paper_abs_diff"] for c in C.CORPORA))
              for n in a["corpora"]["hatemm"]["rows"] if "reproduces_paper_abs_diff" in a["corpora"]["hatemm"]["rows"][n])
          + ".\n")
    print("ROC differences and 95% intervals of every cell are in the JSON.\n")


def e5_k():
    k = json.load(open(C.OUT / "e5_kcurve.json"))
    print("### E5 (3) table: K-scaling curves, AP / ROC / W-AUC (%), official HALT policy (source "
          "`runs/20261212_halt_revision/e1_e5/e5_kcurve.json`)\n")
    print("O = the three Table 1 checkpoints (test-selected at K = 8); A = all 60 revision-7 checkpoints; V = per seed "
          "the checkpoint with the best validation AP + ROC at K = 8. Mean over checkpoints.\n")
    for c in C.CORPORA:
        r = k[c]
        print(f"**{NAMES[c]}** (mean calls actually made on validation, O: "
              + ", ".join("%s→%.1f" % (kk, x) for kk, x in zip(r["O_val"]["K"], r["O_val"]["mean_calls"])) + ")\n")
        print("| set | split | " + " | ".join(f"K = {x}" for x in r["O_val"]["K"]) + " |")
        print("|---|---|" + "---|" * len(r["O_val"]["K"]))
        for x in ("O", "A", "V"):
            for sp in ("val", "test"):
                cv = r[f"{x}_{sp}"]
                cells = ["%s / %s / %s" % tuple(pc(v) for v in row) for row in cv["mean"]]
                cells += ["—"] * (len(r["O_val"]["K"]) - len(cells))
                print("| %s (%d) | %s | %s |" % (x, cv["n_checkpoints"], sp, " | ".join(cells)))
        vr = r["validation_reading"]
        print("\nValidation argmax K (AP, ROC, W-AUC): " + "; ".join(
            "%s: %s" % (x, ", ".join(str(vr[x][m]["argmax_K"]) for m in C.METS)) for x in ("O", "A", "V"))
            + ". Validation K = 8 minus validation maximum (AP, ROC, W-AUC, %): " + "; ".join(
            "%s: %s" % (x, ", ".join("%+.1f" % (100 * vr[x][m]["K8_minus_max"]) for m in C.METS))
            for x in ("O", "A", "V")) + ".\n")


if __name__ == "__main__":
    e1()
    e5_boot()
    e5_abl()
    e5_k()
