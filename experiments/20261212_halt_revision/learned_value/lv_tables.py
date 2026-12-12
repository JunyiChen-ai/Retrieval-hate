"""Tables of the learned-value study from the per-(trial, policy) files of lv_run.py.

    python .../lv_tables.py screen --split test --sets O V [--policies ...] [--out name]
    python .../lv_tables.py select                      # validation metrics of every learned variant, K = 8
    python .../lv_tables.py accept --cand lv:<variant>  # acceptance check on test, O and V trials
    python .../lv_tables.py terciles --cand lv:<variant> [--K 8]

screen: AP / ROC / W-AUC x100, 3-seed means, mean calls, at K = 4 / 8 / 16 / 32; at K = 8 the margin over the better
        of Uniform and One-shot per metric (seeds with a positive difference to Uniform / One-shot) and the difference
        to HALT.
select: per learned variant the validation (AP + ROC + W-AUC) / 3 at K = 8, mean over the O and V checkpoints, per
        corpus and averaged over the three corpora (the selection statistic; validation labels, no fit).
terciles: O trials, test; videos split into terciles of length (all videos: the three metrics on the tercile's
        videos) and hateful videos into terciles of hateful fraction (W-AUC and pooled AP over those videos' seconds),
        metrics from hc.frame_metrics on the subset. Needs the .npz score files (run on the host that holds them)."""
from __future__ import annotations

import argparse
import json

import numpy as np

import lv as V
from lv import A, C

METS = C.METS
BASE = ("uniform", "oneshot")
NAMES = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}


def stem(p):
    return p.replace(":", "-")


def load(split, corpus, trial, policy):
    f = V.OUT / split / corpus / f"{A.trial_name(trial)}__{stem(policy)}.json"
    return json.loads(f.read_text()) if f.exists() else None


def values(split, corpus, policy, sel, K):
    """(3 seeds, 3 metrics) x100 and mean calls; (None, None) if a file or the budget is missing."""
    rows, calls = [], []
    for s in C.SEEDS:
        r = load(split, corpus, sel[s], policy)
        r = None if r is None else r["budgets"].get(str(K))
        if r is None:
            return None, None
        rows.append([100 * r[m] for m in METS])
        calls.append(r["mean_calls"])
    return np.asarray(rows), float(np.mean(calls))


def fmt(v):
    return " / ".join(f"{x:.1f}" for x in v)


def policies_of(split, corpus):
    return sorted({f.name.split("__")[1][:-5].replace("lv-", "lv:") for f in (V.OUT / split / corpus).glob("*__*.json")
                   if not f.name.split("__")[1].startswith("rec_")})


def screen(a):
    lines = []
    for corpus in a.corpora:
        ts = A.trial_sets(corpus)
        pols = a.policies or policies_of(a.split, corpus)
        pols = [p for p in BASE + ("halt",) if p in pols] + [p for p in pols if p not in BASE + ("halt",)]
        for prot in a.sets:
            lines += [f"\n**{NAMES[corpus]}, {a.split}, {prot} trials** (AP / ROC / W-AUC, 3-seed mean)\n",
                      "| policy | " + " | ".join(f"K = {K} | calls" for K in V.KS)
                      + " | margin AP | margin ROC | margin W | d HALT K = 8 |",
                      "|---|" + "---|---|" * len(V.KS) + "---|---|---|---|"]
            base = {b: values(a.split, corpus, b, ts[prot], 8)[0] for b in BASE}
            halt = values(a.split, corpus, "halt", ts[prot], 8)[0]
            for p in pols:
                v8 = values(a.split, corpus, p, ts[prot], 8)[0]
                if v8 is None:
                    continue
                cells = []
                for K in V.KS:
                    v, c = values(a.split, corpus, p, ts[prot], K)
                    cells += ["-", "-"] if v is None else [fmt(v.mean(0)), f"{c:.2f}"]
                marg = []
                for j in range(3):
                    if any(base[b] is None for b in BASE):
                        marg.append("-")
                        continue
                    d = min(v8.mean(0)[j] - base[b].mean(0)[j] for b in BASE)
                    sg = "/".join(str(int((v8[:, j] > base[b][:, j]).sum())) for b in BASE)
                    marg.append(f"{d:+.1f} [{sg}]")
                dh = "-" if halt is None else " / ".join(f"{x:+.1f}" for x in v8.mean(0) - halt.mean(0))
                lines.append(f"| {p} | " + " | ".join(cells + marg + [dh]) + " |")
    text = "\n".join(lines) + "\n"
    (V.OUT / f"{a.out or 'tables_screen_' + a.split}.md").write_text(text)
    print(text)


def select(a):
    stat, per = {}, {}
    for corpus in a.corpora:
        ts = A.trial_sets(corpus)
        for p in policies_of("val", corpus):
            if p.startswith("orc_"):
                continue
            vs = [values("val", corpus, p, ts[prot], 8)[0] for prot in ("O", "V")]
            if any(v is None for v in vs):
                continue
            per.setdefault(p, {})[corpus] = np.concatenate(vs).mean(0)
    lines = ["| policy | " + " | ".join(f"{NAMES[c]} val AP / ROC / W" for c in a.corpora) + " | selection statistic |",
             "|---|---|---|---|---|"]
    for p, d in per.items():
        if len(d) == len(a.corpora):
            stat[p] = float(np.mean([d[c].mean() for c in a.corpora]))
    for p in sorted(stat, key=lambda k: -stat[k]):
        lines.append(f"| {p} | " + " | ".join(fmt(per[p][c]) for c in a.corpora) + f" | {stat[p]:.2f} |")
    text = "\n".join(lines) + "\n"
    (V.OUT / "tables_select.md").write_text(text)
    (V.OUT / "tables_select.json").write_text(json.dumps(stat, indent=1) + "\n")
    print(text)


def accept(a):
    """Acceptance: at K = 8 on every corpus >= +1.0 over both baselines on AP, ROC, W-AUC; not below them at K = 4
    and 16; not more than 0.3 below HALT on AP / ROC at K = 8."""
    lines, ok_all = [], {}
    for prot in a.sets:
        lines += [f"\n**{a.cand}, test, {prot} trials: candidate - baseline (3-seed mean; seeds with a positive "
                  f"difference)**\n", "| corpus | K | vs Uniform AP / ROC / W | vs One-shot AP / ROC / W | vs HALT AP / "
                  "ROC / W | criterion |", "|---|---|---|---|---|---|"]
        ok_all[prot] = True
        for corpus in a.corpora:
            ts = A.trial_sets(corpus)
            for K in (4, 8, 16):
                c = values("test", corpus, a.cand, ts[prot], K)[0]
                d = {b: c - values("test", corpus, b, ts[prot], K)[0] for b in BASE + ("halt",)}
                cell = {b: " / ".join(f"{d[b].mean(0)[j]:+.1f} ({int((d[b][:, j] > 0).sum())}/3)" for j in range(3))
                        for b in d}
                lo = min(d[b].mean(0).min() for b in BASE)
                if K == 8:
                    ok = lo >= 1.0 and d["halt"].mean(0)[:2].min() >= -0.3
                    crit = f">= +1.0 over both and >= -0.3 vs HALT AP / ROC: {'met' if ok else 'NOT met'}"
                else:
                    ok = lo >= 0.0
                    crit = f"not below the baselines: {'met' if ok else 'NOT met'}"
                ok_all[prot] &= bool(ok)
                lines.append(f"| {NAMES[corpus]} | {K} | {cell['uniform']} | {cell['oneshot']} | {cell['halt']} | "
                             f"{crit} |")
        lines.append(f"\nAll criteria, {prot} trials: {'met' if ok_all[prot] else 'NOT met'}.")
    text = "\n".join(lines) + "\n"
    (V.OUT / f"tables_accept_{stem(a.cand)}.md").write_text(text)
    print(text)


def terciles(a):
    pols = ["halt", "uniform", "oneshot", a.cand]
    lines = []
    for corpus in a.corpora:
        labels, ids, gt, _ = C.hc.load_fixed_cohort(corpus)
        vids = list(ids["test"])
        g = [np.asarray(gt["test"][v]) for v in vids]
        ln = np.asarray([len(x) for x in g])
        pos = np.asarray([labels[v] == 1 for v in vids])
        frac = np.asarray([x.mean() for x in g])
        ts = A.trial_sets(corpus)["O"]

        def metric(sub, hate_only):
            out = []
            for p in pols:
                rows = []
                for s in C.SEEDS:
                    z = np.load(V.OUT / "test" / corpus / f"{A.trial_name(ts[s])}__{stem(p)}.npz")
                    assert len(z[f"s{a.K}"]) == ln.sum()
                    sc = np.split(z[f"s{a.K}"].astype(np.float64) / 1e6, np.cumsum(ln)[:-1])
                    idx = [i for i in sub if pos[i]] if hate_only else list(sub)
                    m = C.hc.frame_metrics({vids[i]: sc[i] for i in idx}, {vids[i]: gt["test"][vids[i]] for i in idx},
                                           {vids[i] for i in idx if pos[i]})
                    rows.append([100 * float(m[k]) if m[k] is not None else np.nan for k in METS])
                out.append(np.nanmean(np.asarray(rows), axis=0))
            return out
        for title, key, cand_idx, hate_only in (("video length, all videos", ln, np.arange(len(vids)), False),
                                                ("hateful fraction, hateful videos", frac, np.where(pos)[0], True)):
            e = np.quantile(key[cand_idx], [1 / 3, 2 / 3])
            lines += [f"\n**{NAMES[corpus]}, test, O trials, K = {a.K}, terciles of {title}** (AP / ROC / W-AUC of "
                      f"the tercile's videos)\n", "| tercile | videos | " + " | ".join(pols) + " |",
                      "|---|---|" + "---|" * len(pols)]
            for j, nm in enumerate(("low", "mid", "high")):
                sub = cand_idx[(np.searchsorted(e, key[cand_idx], side="right") == j)]
                rng_ = f"{key[sub].min():.2f}-{key[sub].max():.2f}" if hate_only else f"{key[sub].min()}-{key[sub].max()} s"
                lines.append(f"| {nm} ({rng_}) | {len(sub)} | " + " | ".join(fmt(v) for v in metric(sub, hate_only))
                             + " |")
    text = "\n".join(lines) + "\n"
    (V.OUT / f"tables_terciles_{stem(a.cand)}.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["screen", "select", "accept", "terciles"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--sets", nargs="+", default=["O", "V"])
    ap.add_argument("--policies", nargs="*", default=None)
    ap.add_argument("--cand", default=None)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--corpora", nargs="+", default=list(C.CORPORA))
    a = ap.parse_args()
    {"screen": screen, "select": select, "accept": accept, "terciles": terciles}[a.mode](a)


if __name__ == "__main__":
    main()
