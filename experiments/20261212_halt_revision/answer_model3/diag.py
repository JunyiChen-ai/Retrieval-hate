"""Diagnostics from the stored test scores (.npz of replay.py); sklearn, not evaluator output.
  split: per variant and budget, the video-level ROC-AUC of P(G = 1 | answers), the pooled AP / ROC over the seconds
         of hateful videos only (localisation without the video decision) and of r_t = p_t / P(G = 1) pooled over
         hateful videos; 3-trial means.
  pairs: per hateful video the ROC-AUC under variant A and under variant B at K = 8: share of videos where A is
         higher / B is higher (videos with both classes of seconds).

    python diag.py split --variants ck.ad ord9L.ad [--sets O V]
    python diag.py pairs --a ord9L.ad --b ord9L.os"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import common as C

KS = ("4", "8", "16", "32", "full")


def arrays(corpus, tname, var):
    out = {}
    for sfx in ("", "@full"):
        f = C.OUT / corpus / f"{tname}__{var}{sfx}.npz"
        if f.exists():
            z = np.load(f)
            out.update({k: z[k] for k in z.files})
    return out


def per_video(cp, sc):
    """Split the concatenated test scores into {video: array}."""
    out, i = {}, 0
    for v in cp.vids["test"]:
        n = len(cp.gt["test"][v])
        out[v] = sc[i:i + n] / 1e6
        i += n
    assert i == len(sc)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["split", "pairs"])
    ap.add_argument("--corpora", nargs="+", default=list(C.CORPORA))
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--sets", nargs="+", default=["O", "V"])
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--k", default="8")
    a = ap.parse_args()
    for corpus in a.corpora:
        cp = C.Corpus(corpus, features=False)
        vids = cp.vids["test"]
        y = np.asarray([cp.labels[v] for v in vids])
        hate = [v for v in vids if v in cp.hate["test"]]
        ts = C.trial_sets(corpus)
        for st in a.sets:
            names = [C.trial_name(ts[st][s]) for s in C.SEEDS]
            if a.mode == "split":
                print(f"\n### {corpus} {st}: video ROC of P(G) / hateful-videos-only AP / ROC (x100)")
                for var in a.variants:
                    row = []
                    for k in KS:
                        vals = []
                        for n in names:
                            z = arrays(corpus, n, var)
                            if f"s{k}" not in z:
                                continue
                            sc = per_video(cp, z[f"s{k}"])
                            yp = np.concatenate([np.asarray(cp.gt["test"][v]) for v in hate])
                            sp = np.concatenate([sc[v] for v in hate])
                            vals.append((roc_auc_score(y, z[f"pg{k}"]), average_precision_score(yp, sp),
                                         roc_auc_score(yp, sp)))
                        row.append("-" if len(vals) < 3 else " / ".join(f"{100 * x:.1f}" for x in np.mean(vals, 0)))
                    print(f"| `{var}` | " + " | ".join(row) + " |")
            else:
                wa = wb = nb = 0
                for n in names:
                    za, zb = arrays(corpus, n, a.a), arrays(corpus, n, a.b)
                    sa, sb = per_video(cp, za[f"s{a.k}"]), per_video(cp, zb[f"s{a.k}"])
                    for v in hate:
                        g = np.asarray(cp.gt["test"][v])
                        if g.min() == g.max():
                            continue
                        xa, xb = roc_auc_score(g, sa[v]), roc_auc_score(g, sb[v])
                        wa += xa > xb + 1e-12; wb += xb > xa + 1e-12; nb += 1
                print(f"{corpus} {st} K={a.k}: {a.a} higher in {100 * wa / nb:.0f}%, {a.b} higher in {100 * wb / nb:.0f}% "
                      f"of {nb} (video, trial) pairs")


if __name__ == "__main__":
    main()
