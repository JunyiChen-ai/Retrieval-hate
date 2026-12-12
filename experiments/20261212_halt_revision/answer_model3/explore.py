"""Descriptive statistics of the cached answers per video (diagnostic; validation / test labels are read to describe
the data, nothing here is a method). Per corpus and split:
  A. video-level statistics of the answer levels (all answered queryable nodes; levels residualised by the mean of the
     non-hateful TRAINING videos' nodes of the same length bin): mean, within-video sd, maximum, mean of the top
     quarter; ROC-AUC of each for the video label.
  B. quantiles of the video mean residual for non-hateful and hateful videos.
  C. hateful videos with both kinds of nodes: correlation over videos between the mean residual of the hate-free nodes
     and of the nodes with hate (residuals against the state x length-bin means of the split): is the video component
     shared by the two states?
Output: runs/20261212_halt_revision/answer_model3/explore/<corpus>.json"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import common as C

EDGES = np.asarray([8, 16, 32, 64])


def lbin(length):
    return np.searchsorted(EDGES, length, side="right")


def main():
    od = C.OUT / "explore"
    od.mkdir(parents=True, exist_ok=True)
    for corpus in (sys.argv[1:] or C.CORPORA):
        cp = C.Corpus(corpus, features=False)
        tr_neg = [cp.video_rows(v) for v in cp.ids["train"] if cp.labels[v] == 0 and v in cp.answers]
        o = np.concatenate([r["o"] for r in tr_neg]); lb = np.concatenate([lbin(r["b"] - r["a"]) for r in tr_neg])
        base = np.asarray([o[lb == k].mean() if (lb == k).any() else o.mean() for k in range(len(EDGES) + 1)])
        res = {"corpus": corpus, "base_level_by_length_bin": base.tolist(), "splits": {}}
        for sp in ("train", "val", "test"):
            vids = cp.ids[sp] if sp == "train" else cp.vids[sp]
            stats, y = [], []
            for v in vids:
                if v not in cp.answers:
                    continue
                r = cp.video_rows(v, None if sp == "train" else sp)
                if len(r["o"]) < 2:
                    continue
                e = r["o"] - base[lbin(r["b"] - r["a"])]
                top = np.sort(e)[-max(1, len(e) // 4):]
                stats.append((e.mean(), e.std(), e.max(), top.mean(), len(e)))
                y.append(int(cp.labels[v] == 1))
            S, y = np.asarray(stats), np.asarray(y)
            d = {"n_neg": int((y == 0).sum()), "n_pos": int((y == 1).sum()),
                 "auc": {n: float(roc_auc_score(y, S[:, i])) for i, n in enumerate(("mean", "sd", "max", "top_quarter"))},
                 "mean_q_neg": [float(x) for x in np.quantile(S[y == 0, 0], [.05, .25, .5, .75, .95])],
                 "mean_q_pos": [float(x) for x in np.quantile(S[y == 1, 0], [.05, .25, .5, .75, .95])],
                 "sd_q_neg": [float(x) for x in np.quantile(S[y == 0, 1], [.05, .25, .5, .75, .95])],
                 "sd_q_pos": [float(x) for x in np.quantile(S[y == 1, 1], [.05, .25, .5, .75, .95])]}
            if sp != "train":
                rows = [cp.video_rows(v, sp) for v in vids if cp.labels[v] == 1]
                oo = np.concatenate([r["o"] for r in rows]); ss = np.concatenate([r["state"] for r in rows])
                bb = np.concatenate([lbin(r["b"] - r["a"]) for r in rows])
                cell = {(s_, k): oo[(ss == s_) & (bb == k)].mean() for s_ in (1, 2) for k in range(len(EDGES) + 1)
                        if ((ss == s_) & (bb == k)).any()}
                m1, m2 = [], []
                for r in rows:
                    e = r["o"] - np.asarray([cell[(s_, k)] for s_, k in zip(r["state"], lbin(r["b"] - r["a"]))])
                    if (r["state"] == 1).sum() >= 3 and (r["state"] == 2).sum() >= 3:
                        m1.append(e[r["state"] == 1].mean()); m2.append(e[r["state"] == 2].mean())
                d["state1_state2_video_mean_corr"] = float(np.corrcoef(m1, m2)[0, 1]) if len(m1) > 3 else None
                d["n_videos_both_states"] = len(m1)
                d["sd_video_mean_state1"], d["sd_video_mean_state2"] = float(np.std(m1)), float(np.std(m2))
            res["splits"][sp] = d
            print(corpus, sp, json.dumps(d), flush=True)
        (od / f"{corpus}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
