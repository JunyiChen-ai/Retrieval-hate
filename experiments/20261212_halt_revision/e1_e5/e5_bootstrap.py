"""E5 (1): paired bootstrap by video, 10,000 resamples, HALT against the strongest baseline of every Table 1 column
(three corpora x AP / ROC / W-AUC), with 95% percentile intervals of HALT, of the baseline and of the difference.

Multi-seed handling: one table of resampled video indices per corpus is shared by every method and seed. On each
resample the metric is computed per seed (official rank statistics, common.boot_chunk) and averaged over the seeds
of the method (HALT: 3; baseline: 3 or 1); the replicate of the difference is mean_seeds(HALT) - mean_seeds(baseline).
The interval therefore reflects test-video sampling for the 3-seed mean; seed-to-seed spread is reported separately
(sd over seeds of the point estimates, and each single HALT seed against the baseline mean).
Comparators per column: the best Table 1 row, the best weakly supervised row, the best training-free / VLM row of
Table 1, and (supplementary) the best dense fixed-window row of the appendix window table and the best run with
the taxonomy-question prompt (in no table of the paper).
Also: a probe of how the p-values printed in Table 1 may have been produced (seed-level t-tests), since no script
for them exists in the repository.
    python experiments/20261212_halt_revision/e1_e5/e5_bootstrap.py [--n-boot 10000]
Output runs/20261212_halt_revision/e1_e5/e5_bootstrap_table1.json (+ replicates in e5_boot_<corpus>.npz).
"""
from __future__ import annotations

import argparse
import socket
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                         # noqa: E402

PAPER_P = {"hatemm": (5.5e-3, 1.6e-2, 1.6e-3), "hateclipseg": (1.8e-2, 3.7e-3, None),
           "dehate": (4.1e-3, 3.1e-2, 6.2e-3)}
HALT = "HALT (Ours)"


def ttests(h, b):
    """Seed-level tests between HALT's per-seed values h (3,) and a baseline's per-seed values b (3,) or (1,)."""
    out = {}
    if len(b) == len(h):
        for name, f in (("welch", lambda alt: stats.ttest_ind(h, b, equal_var=False, alternative=alt)),
                        ("student", lambda alt: stats.ttest_ind(h, b, equal_var=True, alternative=alt)),
                        ("paired", lambda alt: stats.ttest_rel(h, b, alternative=alt))):
            out[name + "_two_sided"] = float(f("two-sided").pvalue)
            out[name + "_one_sided"] = float(f("greater").pvalue)
    else:
        out["one_sample_two_sided"] = float(stats.ttest_1samp(h, b[0], alternative="two-sided").pvalue)
        out["one_sample_one_sided"] = float(stats.ttest_1samp(h, b[0], alternative="greater").pvalue)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--corpora", nargs="+", default=list(C.CORPORA))
    a = ap.parse_args()
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "e5_bootstrap n_boot", a.n_boot,
          flush=True)
    out_path = C.OUT / "e5_bootstrap_table1.json"
    res = {"n_boot": a.n_boot, "rng_seed": a.seed, "host": socket.gethostname(), "corpora": {}}
    for corpus in a.corpora:
        gt, labels, hate, vids = C.cohort(corpus)
        runs, point, seedvals = {}, {}, {}
        for name in C.ROWS:
            r = C.row_runs(name, corpus)
            if not r:
                continue
            runs[name] = r
            vals = np.array([[C.official(sc, gt, hate)[0][m] for m in C.METS] for _, _, sc in r])
            seedvals[name], point[name] = vals, vals.mean(0)
        groups = {"best_table1": ("weak", "unimodal", "vlm"), "best_weak": ("weak", "unimodal"),
                  "best_vlm_table1": ("vlm",), "best_dense_appendix": ("vlm_appendix",),
                  "best_dense_unpublished_prompt": ("vlm_unpublished",)}
        comp = {}
        for mi, m in enumerate(C.METS):
            for g, grp in groups.items():
                cand = [(point[n][mi], n) for n in runs if C.ROWS[n][1] in grp]
                comp[(m, g)] = max(cand)[1]
        need = [HALT] + sorted(set(comp.values()))
        sets, owner = [], []
        for n in need:
            for tag, _, sc in runs[n]:
                sets.append(sc)
                owner.append(n)
        owner = np.array(owner)
        idx = C.resample_indices(len(vids), a.n_boot, a.seed + C.CORPORA.index(corpus))
        print(corpus, "videos", len(vids), "score sets", len(sets), "comparators", sorted(set(comp.values())),
              flush=True)
        boot = C.bootstrap_metrics(sets, gt, hate, vids, idx, a.workers)       # (B, n_sets, 3)
        np.savez_compressed(C.OUT / f"e5_boot_{corpus}.npz", boot=boot.astype(np.float32), owner=owner,
                            metrics=np.array(C.METS))
        bmean = {n: boot[:, owner == n, :].mean(1) for n in need}               # mean over seeds per resample
        halt_cols = np.where(owner == HALT)[0]
        rc = {"n_videos": len(vids), "n_hateful": len(hate),
              "halt": {m: {"mean": float(point[HALT][mi]), "seed_sd": float(seedvals[HALT][:, mi].std(ddof=1)),
                           "per_seed": seedvals[HALT][:, mi].tolist(),
                           "ci95": [float(np.percentile(bmean[HALT][:, mi], 2.5)),
                                    float(np.percentile(bmean[HALT][:, mi], 97.5))],
                           "boot_se": float(bmean[HALT][:, mi].std(ddof=1))} for mi, m in enumerate(C.METS)},
              "comparisons": {}}
        for (m, g), n in comp.items():
            mi = C.METS.index(m)
            s = C.boot_summary(point[HALT][mi], point[n][mi], bmean[HALT][:, mi], bmean[n][:, mi])
            s["baseline"] = n
            s["baseline_n_seeds"] = len(runs[n])
            s["baseline_seed_sd"] = float(seedvals[n][:, mi].std(ddof=1)) if len(runs[n]) > 1 else None
            s["halt_single_seed_vs_baseline_mean"] = [
                {k: C.boot_summary(seedvals[HALT][j, mi], point[n][mi], boot[:, col, mi], bmean[n][:, mi])[k]
                 for k in ("diff", "diff_ci95", "p_one_sided", "p_two_sided")}
                for j, col in enumerate(halt_cols)]
            s["seed_level_ttests"] = ttests(seedvals[HALT][:, mi], seedvals[n][:, mi])
            if g == "best_table1":
                s["paper_table1_p"] = PAPER_P[corpus][mi]
            rc["comparisons"].setdefault(m, {})[g] = s
            print("  %-7s %-26s %-28s HALT %.4f [%.4f, %.4f]  base %.4f  diff %+.4f [%+.4f, %+.4f]  p1 %.4g p2 %.4g"
                  % (m, g, n[:28], s["a"], *s["a_ci95"], s["b"], s["diff"], *s["diff_ci95"], s["p_one_sided"],
                     s["p_two_sided"]), flush=True)
        res["corpora"][corpus] = rc
        C.dump(out_path, res)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
