"""Tables of the reviewer controls (README.md) from runs/20261212_halt_revision/controls: 3-seed mean ± sd (n - 1)
of the test metrics, x100. Prints markdown; writes summary.json next to the results.
    python experiments/20261212_halt_revision/controls/summarize.py"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "runs/20261212_halt_revision/controls"
CORPORA = ("hatemm", "hateclipseg", "dehate")
NAMES = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
SEEDS = (234, 2025, 3407)
SUMMARY = {}


def load(c, var, sub=""):
    out = {}
    for f in sorted((R / sub / c).glob(f"seed*__{var}.json")):
        r = json.loads(f.read_text())
        out[r["seed"]] = r
    return [out[s] for s in SEEDS] if all(s in out for s in SEEDS) else None


def get(r, K, key):
    b = r["budgets"][str(K)]
    if key in b:
        return b[key]
    d = b["diagnostic"]
    if "." in key:
        k1, k2 = key.split(".")
        return d[k1][k2]
    return d[key]


def vals(c, var, K, key, sub=""):
    """per-seed values; var may be a list of variants (averaged per seed, e.g. the random draws)."""
    vs = [var] if isinstance(var, str) else var
    rs = [load(c, v, sub) for v in vs]
    if any(r is None for r in rs):
        return None
    return np.mean([[get(r, K, key) for r in rr] for rr in rs], axis=0)


def ms(x, scale=100.0, nd=1):
    if x is None:
        return "n/a"
    x = np.asarray(x, dtype=np.float64) * scale
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}"


def table(title, rows, K, cols, sub="", ref=None):
    """rows: (label, variant or list, K override or None). cols: (header, key, scale, decimals)."""
    print(f"\n**{title}**\n")
    head = ["corpus", "variant"] + [h for h, *_ in cols] + (["ΔAP vs HALT (paired)"] if ref else [])
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for c in CORPORA:
        for label, var, Kr in rows:
            k = K if Kr is None else Kr
            cells = []
            for h, key, sc, nd in cols:
                v = vals(c, var, k, key, sub)
                cells.append(ms(v, sc, nd))
                if v is not None:
                    SUMMARY.setdefault(title, {}).setdefault(c, {}).setdefault(label, {})[h] = [float(x) for x in v]
            if ref:
                a, b = vals(c, ref, K, "pooled_ap", sub), vals(c, var, k, "pooled_ap", sub)
                cells.append("n/a" if a is None or b is None else ms(a - b))
            print(f"| {NAMES[c]} | {label} | " + " | ".join(cells) + " |")


MAIN = [("AP", "pooled_ap", 100, 1), ("ROC", "pooled_roc", 100, 1), ("W-AUC", "within_roc", 100, 1),
        ("pos-only AP (diag.)", "pos_only_ap", 100, 1), ("video ROC of P(G) (diag.)", "video_roc_pG", 100, 1),
        ("mean calls", "mean_calls", 1, 2)]
RANDOM = [f"random_r{i}" for i in range(5)]

print("## Experiment 1: coupling table")
for K in (8, 16):
    table(f"E1, K = {K}", [
        ("K = 0 (prior)", "halt", 0), (f"Uniform + Tree", f"uniform{K}", None),
        (f"Uniform + Tree, filled", f"uniform{K}_fill", None), ("Random + Tree (5 draws)", RANDOM, None),
        ("One-shot EIG + Tree (sequential)", "oneshot", None),
        ("One-shot EIG + Tree (joint disjoint plan)", f"oneshot_joint{K}", None),
        ("Node EIG (greedy, sequential)", "node_eig", None), ("Full HALT", "halt", None)], K, MAIN, ref="halt")

# overlap of the question sets with HALT's at K = 8
print("\n**E1: share of HALT's first 8 questions also asked by the variant (mean over videos, then seeds), and mean "
      "length of the first 8 asked intervals**\n")
print("| corpus | variant | overlap with HALT ×100 | mean interval length |")
print("|---|---|---|---|")
for c in CORPORA:
    for var in ("halt", "oneshot", "oneshot_joint8", "uniform8_fill", "random_r0", "node_eig", "nowave", "count_length",
                "count_one"):
        ov, ln = [], []
        for f in sorted((R / c).glob(f"seed*__{var}.asked.json")):
            a = json.loads(f.read_text())
            h = json.loads(Path(str(f).replace(f"__{var}.asked", "__halt.asked")).read_text()) \
                if Path(str(f).replace(f"__{var}.asked", "__halt.asked")).exists() else None
            o, l = [], []
            for v, iv in a.items():
                iv = iv[:8]
                if not iv:
                    continue
                if h is not None:
                    hs = {tuple(x) for x in h[v][:8]}
                    o.append(len(hs & {tuple(x) for x in iv}) / max(len(hs), 1))
                l.append(np.mean([b - a_ for a_, b in iv]))
            ov.append(np.mean(o) if o else np.nan)
            ln.append(np.mean(l))
        if len(ov) == 3:
            print(f"| {NAMES[c]} | {var} | {ms(ov)} | {np.mean(ln):.1f} s |")
            SUMMARY.setdefault("E1 overlap", {}).setdefault(c, {})[var] = {"overlap": [float(x) for x in ov],
                                                                           "mean_len_s": [float(x) for x in ln]}

print("\n## Experiment 2: closed-form versus enumerated frame-level EIG")
table("E2, K = 8 metrics by the score that chooses the question (all test videos)", [
    ("HALT closed form", "halt", None), ("enumerated, HALT weighting (enum_chain)", "enum_chain", None),
    ("enumerated, plain frame sum (enum_sum)", "enum_sum", None)], 8, MAIN, sub="enum", ref="halt")
print("\n**E2: agreement on the same candidates along HALT's trajectory (steps 0–7), mean over steps, then seeds. "
      "Spearman on steps with ≥ 3 candidates, top-1 on ≥ 2, top-3 overlap on ≥ 4**\n")
PAIRS = (("halt", "enum_chain"), ("halt_len", "enum_sum"), ("halt", "enum_sum"), ("node_eig", "enum_sum"),
         ("enum_chain", "enum_sum"))
print("| corpus | pair (first ~ reference) | Spearman | top-1 same | top-3 overlap | first's choice in reference top-3 "
      "| reference value reached by first's choice | steps (≥ 2 cand.) |")
print("|---|---|---|---|---|---|---|---|")
TIMES, BYSTEP = {}, {}
for c in CORPORA:
    per_seed = {p: [] for p in PAIRS}
    tt, nrow, bs = [], [], []
    for f in sorted((R / "enum" / c).glob("seed*__halt.steps.npz")):
        z = np.load(f, allow_pickle=False)
        M, cols = z["rows"], [str(x) for x in z["cols"]]
        ix = {k: i for i, k in enumerate(cols)}
        n = M[:, ix["n_cand"]]
        for p in PAIRS:
            k = f"{p[0]}~{p[1]}:"
            per_seed[p].append([np.nanmean(M[n >= 3, ix[k + "spearman"]]), M[n >= 2, ix[k + "top1"]].mean(),
                                M[n >= 4, ix[k + "top3_overlap"]].mean(), M[n >= 4, ix[k + "top1_in_top3"]].mean(),
                                np.nanmean(M[n >= 2, ix[k + "value_share"]])])
        tt.append([M[:, ix[k]].mean() * 1e3 for k in ("t_node_eig", "t_halt", "t_enum", "t_posterior")]
                  + [np.median(M[:, ix["t_enum"]] / M[:, ix["t_halt"]]), n.mean()])
        nrow.append(int((n >= 2).sum()))
        k = "halt~enum_chain:"
        bs.append([[np.nanmean(M[(M[:, 0] == s) & (n >= 3), ix[k + "spearman"]]),
                    M[(M[:, 0] == s) & (n >= 2), ix[k + "top1"]].mean()] for s in range(8)])
    if len(tt) != 3:
        continue
    for p in PAIRS:
        A = np.asarray(per_seed[p])
        print(f"| {NAMES[c]} | {p[0]} ~ {p[1]} | " + " | ".join(
            f"{A[:, j].mean():.3f} ± {A[:, j].std(ddof=1):.3f}" for j in range(5)) + f" | {int(np.mean(nrow))} |")
        SUMMARY.setdefault("E2 agreement", {}).setdefault(c, {})[f"{p[0]}~{p[1]}"] = A.tolist()
    TIMES[c], BYSTEP[c] = np.asarray(tt), np.asarray(bs)
print("\n**E2: HALT ~ enum_chain by step (Spearman / top-1 same), mean over seeds**\n")
print("| corpus | " + " | ".join(f"step {s}" for s in range(8)) + " |")
print("|" + "---|" * 9)
for c, B in BYSTEP.items():
    print(f"| {NAMES[c]} | " + " | ".join(f"{B[:, s, 0].mean():.3f} / {B[:, s, 1].mean():.3f}" for s in range(8)) + " |")
print("\n**E2: time to score all candidates of one video at one step (ms, mean over videos and steps, 1 CPU thread, "
      "machine shared with the other control runs), mean over seeds**\n")
print("| corpus | Node EIG | HALT closed form | enumerated | exact posterior (needed once per step by all) | "
      "median enumerated / HALT | mean candidates |")
print("|---|---|---|---|---|---|---|")
for c, A in TIMES.items():
    m = A.mean(0)
    print(f"| {NAMES[c]} | {m[0]:.3f} | {m[1]:.2f} | {m[2]:.0f} | {m[3]:.1f} | {m[4]:.0f}× | {m[5]:.1f} |")
    SUMMARY.setdefault("E2 time_ms", {})[c] = A.tolist()
for c in CORPORA:
    devs = [json.loads(f.read_text())["max_martingale_deviation"] for f in sorted((R / "enum" / c).glob("seed*__*.json"))]
    if devs:
        print(f"\n{NAMES[c]}: largest |Σ_o P(o) P(y_t | o) − p_t| over all enumerations {max(devs):.1e}")

print("\n## Experiment 3: correlated evidence")
for K in (8, 16):
    table(f"E3 (a, b), K = {K}", [("Full HALT (wave)", "halt", None), ("w/o wave (pure greedy)", "nowave", None),
                                  ("disjoint only", "disjoint_only", None)], K, MAIN, ref="halt")
table("E3 (b) disjoint only at its largest reachable budget", [("disjoint only, all it can ask", "disjoint_only", "full")],
      8, MAIN + [("max calls of a video", "max_calls", 1, 0)])
for key, h in (("pooled_ap", "AP"), ("within_roc", "W-AUC"), ("pooled_roc", "ROC")):
    print(f"\n**E3 (c) likelihood tempering, {h} by budget**\n")
    print("| corpus | α | " + " | ".join(f"K = {k}" for k in (8, 16, 32, 64, "full")) + " |")
    print("|" + "---|" * 7)
    for c in CORPORA:
        for lab, var in (("0.5", "temper_0.5"), ("0.75", "temper_0.75"), ("1.0 (hook)", "temper_1.0"),
                         ("HALT (no hook)", "halt")):
            cells = [ms(vals(c, var, k, key)) for k in (8, 16, 32, 64, "full")]
            print(f"| {NAMES[c]} | {lab} | " + " | ".join(cells) + " |")
            SUMMARY.setdefault(f"E3c {h}", {}).setdefault(c, {})[lab] = [
                None if vals(c, var, k, key) is None else [float(x) for x in vals(c, var, k, key)]
                for k in (8, 16, 32, 64, "full")]
KS = (0, 1, 2, 4, 8, 16, 32, 64, "full")
for lab, var in (("HALT", "halt"), ("α = 0.5", "temper_0.5")):
    ks = KS if var == "halt" else (8, 16, 32, 64, "full")
    for key, h, sc, nd in (("calib_second.ece", "per-second ECE ×100", 100, 1), ("calib_second.nll", "per-second NLL", 1, 3),
                           ("calib_video.ece", "video ECE ×100", 100, 1), ("calib_video.nll", "video NLL", 1, 3)):
        print(f"\n**E3 (d) {lab}: {h} by budget (diagnostic, not evaluator)**\n")
        print("| corpus | " + " | ".join(f"K = {k}" for k in ks) + " |")
        print("|" + "---|" * (len(ks) + 1))
        for c in CORPORA:
            print(f"| {NAMES[c]} | " + " | ".join(ms(vals(c, var, k, key), sc, nd) for k in ks) + " |")
            SUMMARY.setdefault(f"E3d {lab} {h}", {})[c] = [
                None if vals(c, var, k, key) is None else [float(x) for x in vals(c, var, k, key)] for k in ks]

print("\n## Experiment 4: effective-count control")
for K in (8, 16):
    table(f"E4, K = {K}", [("weight L (frame sum)", "count_length", None), ("weight 1 (frame mean)", "count_one", None),
                           ("1 + (L − 1) r (HALT)", "halt", None), ("HALT through the callable hook (check)",
                                                                    "halt_callable", None)], K, MAIN, ref="halt")
print("\nswitch rate r per corpus / seed: " + "; ".join(
    f"{NAMES[c]} " + ", ".join(f"{r['switch_rate']:.4f}" for r in (load(c, 'halt') or [])) for c in CORPORA))

print("\n## Experiment 5: label-free prior weight c*")
print("\nfitted (a, b, c*) per corpus / seed: " + "; ".join(
    f"{NAMES[c]} " + ", ".join("(%.3g, %.3g, %.4f)" % tuple(r["prior_weight_abc"]) for r in (load(c, 'halt') or []))
    for c in CORPORA))
CAL = [("AP", "pooled_ap", 100, 1), ("ROC", "pooled_roc", 100, 1), ("W-AUC", "within_roc", 100, 1),
       ("sec ECE ×100", "calib_second.ece", 100, 1), ("sec NLL", "calib_second.nll", 1, 3),
       ("sec mean p", "calib_second.mean_p", 100, 1), ("sec base rate", "calib_second.base_rate", 100, 1),
       ("video ECE ×100", "calib_video.ece", 100, 1), ("video NLL", "calib_video.nll", 1, 3)]
for K in (0, 8):
    table(f"E5, K = {K} (calibration columns: diagnostic, not evaluator)",
          [("c = 1", "c1", None), ("c = c*", "halt", None)], K, CAL, ref="halt")
rel = {}
for c in CORPORA:
    for var in ("c1", "halt"):
        rs = load(c, var)
        if rs is None:
            continue
        for r in rs:
            for K in ("0", "8"):
                d = r["budgets"][K]["diagnostic"]
                rel.setdefault(c, {}).setdefault(var, {}).setdefault(K, {})[str(r["seed"])] = {
                    "second": d["calib_second"]["bins"], "video": d["calib_video"]["bins"]}
(R / "e5_reliability.json").write_text(json.dumps(rel, indent=1) + "\n")
(R / "summary.json").write_text(json.dumps(SUMMARY, indent=1) + "\n")
print(f"\nwritten: {(R / 'summary.json').relative_to(ROOT)}, {(R / 'e5_reliability.json').relative_to(ROOT)}")
