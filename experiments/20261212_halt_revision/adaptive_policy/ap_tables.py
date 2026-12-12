"""Tables of the adaptive-policy study from the per-(trial, policy) files of replay.py.

    python experiments/20261212_halt_revision/adaptive_policy/ap_tables.py screen  [--policies ...] [--out name]
    python experiments/20261212_halt_revision/adaptive_policy/ap_tables.py final --cand <policy> [--boot 2000]

screen: K = 4 / 8 / 16, O and V trials, 3-seed means x100 (AP / ROC / W-AUC), mean calls, and at K = 8 the margin of
        every policy over the better of Uniform and One-shot per metric with the number of seeds agreeing in sign.
final:  protocols (i) own test-selected trial of the 20 per seed (largest test (AP + ROC) / 2 at K = 8 under the policy
        itself), (ii) V trials, (iii) O trials; per-seed values; paired bootstrap over test videos (same resampled
        videos for both policies and all seeds; statistic = 3-seed mean of the difference; 95% percentile interval).
        Pooled AP / ROC of a resample use the evaluator's formulas (hc.fec.average_precision, rank_roc_auc) on the
        stored scores; W-AUC of a resample = mean of the evaluator's per-video AUC over the resampled hateful videos.
Needs the .npz files for the bootstrap (run on the host that holds them)."""
from __future__ import annotations

import argparse
import json

import numpy as np

import ap_common as A
from ap_common import C

METS = C.METS
BASE = ("uniform", "oneshot")
NAMES = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}


def load(corpus, trial, policy):
    f = A.OUT / corpus / f"{A.trial_name(trial)}__{policy}.json"
    return json.loads(f.read_text()) if f.exists() else None


def pick(corpus, policy, protocol, ts):
    """{seed: trial} of a protocol for a policy, or None if files are missing."""
    if protocol in ("O", "V"):
        sel = ts[protocol]
    else:                                         # "own": the policy's own test-selected trial per seed
        sel = {}
        for s in C.SEEDS:
            rs = [(t, load(corpus, t, policy)) for t in ts["ALL"][s]]
            if any(r is None or "8" not in r["budgets"] for _, r in rs):
                return None
            sel[s] = max(rs, key=lambda x: x[1]["budgets"]["8"]["pooled_ap"] + x[1]["budgets"]["8"]["pooled_roc"])[0]
    if any(load(corpus, t, policy) is None for t in sel.values()):
        return None
    return sel


def values(corpus, policy, sel, K):
    """(3 seeds, 3 metrics) x100 and mean calls; None if the budget is missing."""
    rows, calls = [], []
    for s in C.SEEDS:
        r = load(corpus, sel[s], policy)["budgets"].get(str(K))
        if r is None:
            return None, None
        rows.append([100 * r[m] for m in METS])
        calls.append(r["mean_calls"])
    return np.asarray(rows), float(np.mean(calls))


def fmt(v):
    return " / ".join(f"{x:.1f}" for x in v)


def screen(policies, out):
    lines = []
    for corpus in C.CORPORA:
        ts = A.trial_sets(corpus)
        pols = policies or sorted({f.name.split("__")[1][:-5] for f in (A.OUT / corpus).glob("*__*.json")})
        pols = [p for p in BASE + ("halt",) if p in pols] + [p for p in pols if p not in BASE + ("halt",)]
        for prot in ("O", "V"):
            lines += [f"\n**{NAMES[corpus]}, {prot} trials** (AP / ROC / W-AUC, 3-seed mean; margin at K = 8 = policy "
                      f"- max(Uniform, One-shot) per metric, in brackets the seeds with a positive difference to "
                      f"Uniform / to One-shot)\n",
                      "| policy | K = 4 | calls | K = 8 | calls | K = 16 | calls | margin AP | margin ROC | margin W |"
                      " d HALT K = 8 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            base = {b: values(corpus, b, ts[prot], 8)[0] if pick(corpus, b, prot, ts) else None for b in BASE}
            halt = values(corpus, "halt", ts[prot], 8)[0] if pick(corpus, "halt", prot, ts) else None
            for p in pols:
                if pick(corpus, p, prot, ts) is None:
                    continue
                cells = []
                for K in A.KS:
                    v, c = values(corpus, p, ts[prot], K)
                    cells += ["-", "-"] if v is None else [fmt(v.mean(0)), f"{c:.2f}"]
                v8 = values(corpus, p, ts[prot], 8)[0]
                marg = []
                for j in range(3):
                    if v8 is None or any(base[b] is None for b in BASE):
                        marg.append("-")
                        continue
                    d = min(v8.mean(0)[j] - base[b].mean(0)[j] for b in BASE)
                    sg = "/".join(str(int((v8[:, j] > base[b][:, j]).sum())) for b in BASE)
                    marg.append(f"{d:+.1f} [{sg}]")
                dh = "-" if v8 is None or halt is None else fmt(v8.mean(0) - halt.mean(0))
                lab = p + (" (labels)" if load(corpus, ts[prot][C.SEEDS[0]], p)["uses_labels"] else "")
                lines.append(f"| {lab} | " + " | ".join(cells + marg + [dh]) + " |")
    text = "\n".join(lines) + "\n"
    (A.OUT / f"{out}.md").write_text(text)
    print(text)


# ---------------------------------------------------------------------------------------------- final + bootstrap
class Scores:
    def __init__(self, corpus):
        labels, ids, gt, _ = C.hc.load_fixed_cohort(corpus)
        self.vids = list(ids["test"])
        self.gt = [np.asarray(gt["test"][v]) for v in self.vids]
        self.pos = np.asarray([labels[v] == 1 for v in self.vids])
        self.len = np.asarray([len(g) for g in self.gt])
        self.corpus = corpus

    def per_video(self, trial, policy, K):
        z = np.load(A.OUT / self.corpus / f"{A.trial_name(trial)}__{policy}.npz")
        s = z[f"s{K}"].astype(np.float64) / 1e6
        assert len(s) == self.len.sum()
        sc = np.split(s, np.cumsum(self.len)[:-1])
        auc = np.asarray([(C.hc.fec.rank_roc_auc(x, g) if p else None) for x, g, p in zip(sc, self.gt, self.pos)],
                         dtype=object)
        return sc, np.asarray([np.nan if a is None else a for a in auc], dtype=np.float64)

    def metrics(self, sc, auc, idx):
        s = np.concatenate([sc[i] for i in idx])
        y = np.concatenate([self.gt[i] for i in idx])
        w = auc[idx]
        return np.asarray([C.hc.fec.average_precision(s, y), C.hc.fec.rank_roc_auc(s, y), np.nanmean(w)]) * 100


def bootstrap(S, corpus, pa, sa, pb, sb, K, n, rng):
    """Paired bootstrap of the 3-seed mean of metric(pa) - metric(pb) at budget K. -> point (3,), lo, hi, and the
    share of resamples with a positive difference."""
    A_ = [S.per_video(sa[s], pa, K) for s in C.SEEDS]
    B_ = [S.per_video(sb[s], pb, K) for s in C.SEEDS]
    full = np.arange(len(S.vids))
    point = np.mean([S.metrics(*a, full) - S.metrics(*b, full) for a, b in zip(A_, B_)], axis=0)
    D = np.empty((n, 3))
    for i in range(n):
        idx = rng.integers(0, len(full), len(full))
        D[i] = np.mean([S.metrics(*a, idx) - S.metrics(*b, idx) for a, b in zip(A_, B_)], axis=0)
    return point, np.quantile(D, .025, axis=0), np.quantile(D, .975, axis=0), (D > 0).mean(0)


def final(cand, n_boot, out, protocols, extra, boot_ks=(8,), corpora=C.CORPORA):
    lines, js = [], {}
    rows = [cand, "uniform", "oneshot", "halt"] + list(extra)
    for corpus in corpora:
        ts = A.trial_sets(corpus)
        S = Scores(corpus) if n_boot else None
        for prot in protocols:
            sel = {p: pick(corpus, p, prot, ts) for p in rows}
            if any(v is None for v in sel.values()):
                print("missing", corpus, prot, [p for p, v in sel.items() if v is None])
                continue
            title = {"own": "(i) own test-selected trial per policy", "V": "(ii) validation-selected trials",
                     "O": "(iii) fixed O trials"}[prot]
            lines += [f"\n**{NAMES[corpus]}, protocol {title}** (AP / ROC / W-AUC x100; 3-seed mean, then seeds "
                      f"234, 2025, 3407)\n", "| policy | trials | K | mean | seed 234 | seed 2025 | seed 3407 | calls |",
                      "|---|---|---|---|---|---|---|---|"]
            for p in rows:
                for K in A.KS:
                    v, c = values(corpus, p, sel[p], K)
                    if v is None:
                        continue
                    tr = ", ".join(sel[p][s].name[5:] for s in C.SEEDS)
                    lines.append(f"| {p} | {tr} | {K} | {fmt(v.mean(0))} | " + " | ".join(fmt(x) for x in v)
                                 + f" | {c:.2f} |")
                    js[f"{corpus}|{prot}|{p}|{K}"] = {"mean": v.mean(0).tolist(), "seeds": v.tolist(), "calls": c,
                                                      "trials": [sel[p][s].name for s in C.SEEDS]}
            lines += [f"\n{NAMES[corpus]}, {title}: {cand} - baseline, 3-seed mean difference"
                      + (f" [95% paired bootstrap interval over test videos, {n_boot} resamples, at K = "
                         f"{', '.join(map(str, boot_ks))}]" if n_boot else "")
                      + ", seeds with a positive difference\n",
                      "| K | against | AP | ROC | W-AUC |", "|---|---|---|---|---|"]
            for K in A.KS:
                va, _ = values(corpus, cand, sel[cand], K)
                for b in rows[1:]:
                    vb, _ = values(corpus, b, sel[b], K)
                    if va is None or vb is None or b == cand:
                        continue
                    d = va - vb
                    if n_boot and K in boot_ks:
                        rng = np.random.default_rng([20261212, K])
                        pt, lo, hi, share = bootstrap(S, corpus, cand, sel[cand], b, sel[b], K, n_boot, rng)
                        assert np.allclose(pt, d.mean(0), atol=2e-3), (pt, d.mean(0))
                        cells = [f"{d.mean(0)[j]:+.1f} [{lo[j]:+.1f}, {hi[j]:+.1f}] ({int((d[:, j] > 0).sum())}/3)"
                                 for j in range(3)]
                        js[f"{corpus}|{prot}|{cand}-{b}|{K}"] = {"mean": d.mean(0).tolist(), "seeds": d.tolist(),
                                                                 "lo": lo.tolist(), "hi": hi.tolist(),
                                                                 "share_positive": share.tolist()}
                    else:
                        cells = [f"{d.mean(0)[j]:+.1f} ({int((d[:, j] > 0).sum())}/3)" for j in range(3)]
                        js[f"{corpus}|{prot}|{cand}-{b}|{K}"] = {"mean": d.mean(0).tolist(), "seeds": d.tolist()}
                    lines.append(f"| {K} | {b} | " + " | ".join(cells) + " |")
            print("\n".join(lines[-40:]), flush=True)
    (A.OUT / f"{out}.md").write_text("\n".join(lines) + "\n")
    (A.OUT / f"{out}.json").write_text(json.dumps(js, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("screen", "final"))
    ap.add_argument("--policies", nargs="*", default=None)
    ap.add_argument("--cand", default=None)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--protocols", nargs="+", default=["own", "V", "O"])
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--boot-ks", nargs="+", type=int, default=[8])
    ap.add_argument("--corpora", nargs="+", default=list(C.CORPORA))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mode == "screen":
        screen(a.policies, a.out or "tables_screen")
    else:
        final(a.cand, a.boot, a.out or f"tables_final_{a.cand}", a.protocols, a.extra, tuple(a.boot_ks), a.corpora)


if __name__ == "__main__":
    main()
