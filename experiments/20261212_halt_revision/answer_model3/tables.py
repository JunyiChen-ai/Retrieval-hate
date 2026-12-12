"""Tables of the answer-model study from the replay JSON files (README.md).

    python tables.py screen [--variants ...] [--sets O V] [--split test] [--out tables_screen]

screen: per corpus and trial set, every variant's AP / ROC / W-AUC (x100, 3-trial means) at K = 4, 8, 16, 32, full, and
for each model the differences adaptive - uniform and adaptive - one-shot at K = 4, 8, 16 with the number of seeds
whose difference is positive."""
from __future__ import annotations

import argparse
import json

import numpy as np

import common as C

KS = ("4", "8", "16", "32", "full")


def load(corpus, tname, var):
    r = {}
    for sfx in ("", "@full"):
        f = C.OUT / corpus / f"{tname}__{var}{sfx}.json"
        if f.exists():
            d = json.loads(f.read_text())
            for sp, m in d["splits"].items():
                r.setdefault(sp, {}).update(m)
    return r


def cell(rs, split, k):
    """3-trial mean of the metrics (x100) or None when a trial lacks the budget."""
    vals = []
    for r in rs:
        m = r.get(split, {}).get(k)
        if m is None:
            return None
        vals.append([100 * m[x] for x in C.METS] + [m["mean_calls"]])
    return np.asarray(vals)


def fmt(v):
    return "-" if v is None else " / ".join(f"{x:.1f}" for x in v.mean(0)[:3])


def screen(a):
    lines = []
    for corpus in a.corpora:
        ts = C.trial_sets(corpus)
        for st in a.sets:
            names = [C.trial_name(ts[st][s]) for s in C.SEEDS]
            variants = a.variants or sorted({f.name.split("__")[1][:-5].replace("@full", "")
                                             for n in names for f in (C.OUT / corpus).glob(f"{n}__*.json")
                                             if not f.name.endswith(".probe.json")})
            data = {v: [load(corpus, n, v) for n in names] for v in variants}
            lines += [f"\n### {corpus}, {st} trials, {a.split} ({', '.join(names)})\n",
                      "| variant | " + " | ".join(f"K={k}" for k in KS) + " | calls K=8 |", "|---|" + "---|" * (len(KS) + 1)]
            for v in variants:
                cs = [cell(data[v], a.split, k) for k in KS]
                if all(c is None for c in cs):
                    continue
                c8 = "-" if cs[1] is None else f"{cs[1].mean(0)[3]:.2f}"
                lines.append(f"| `{v}` | " + " | ".join(fmt(c) for c in cs) + f" | {c8} |")
            models = sorted({v.split(".")[0] + (".k" if v.endswith(".k") else "") for v in variants})
            lines += ["", "| model | against | " + " | ".join(f"K={k}: dAP / dROC / dW (seeds +)" for k in ("4", "8", "16")) + " |",
                      "|---|---|---|---|---|"]
            for mdl in models:
                base, k_ = (mdl[:-2], ".k") if mdl.endswith(".k") else (mdl, "")
                ad = f"{base}.ad{k_}"
                if ad not in data:
                    continue
                for other, nm in ((f"{base}.un{k_}", "Uniform"), (f"{base}.os{k_}", "One-shot"), ("ck.ad", "current HALT")):
                    if other not in data or other == ad:
                        continue
                    row = []
                    for k in ("4", "8", "16"):
                        x, y = cell(data[ad], a.split, k), cell(data[other], a.split, k)
                        if x is None or y is None:
                            row.append("-")
                            continue
                        d = (x - y)[:, :3]
                        row.append(" / ".join(f"{d[:, i].mean():+.1f} ({int((d[:, i] > 0).sum())})" for i in range(3)))
                    if any(x != "-" for x in row):
                        lines.append(f"| `{mdl}` | {nm} | " + " | ".join(row) + " |")
    out = C.OUT / f"{a.out}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["screen"])
    ap.add_argument("--corpora", nargs="+", default=list(C.CORPORA))
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--sets", nargs="+", default=["O", "V"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="tables_screen")
    a = ap.parse_args()
    screen(a)


if __name__ == "__main__":
    main()
