"""
Phase 4 - open-set rejection.

The closed-set classifiers must assign one of salsa/bachata/zouk to every
chunk, so a song from an unseen scene (tango, kizomba, reggaeton, funk) is
forced into a class it doesn't belong to. Two questions here: where do the
unseen scenes land, and can we abstain instead of guessing?

Two detectors, both calibrated to keep 95% of real chunks (i.e. reject the
5% that look least familiar), then judged on how many negatives they catch
at that budget, plus a threshold-free AUROC:
  - max-softmax: reject when the classifier's top probability is low
  - kNN distance: reject when a chunk sits far from the training manifold

Closed-set scores are measured leave-one-set-out, same grouping as Phase 2,
so the threshold is never fit on chunks its reference has already seen.

  python open_set.py                    # rhythm features (default)
  python open_set.py --features all     # all 58 features

Needs artifacts/{rf,svm}_<features>.joblib from main.py --features <same>.
"""
import os
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score

from validation import (
    HERE, LABEL_COLS, ALL_FEATURES, FEATURE_BLOCKS, CLASSES,
    load_closed_set, loso_oof,
)

ARTIFACTS = os.path.join(HERE, "artifacts")
KEEP = 0.95   # fraction of real chunks we agree not to reject

# same choices as main.py's --features, so artifact tags always line up
FEATURE_SETS = {"all": ALL_FEATURES, "rhythm": FEATURE_BLOCKS["rhythm"]}


def load_open_set(path=None, features=None):
    # the 4 negative sets: every label zero, none of the three trained scenes
    path = path or os.path.join(HERE, "dataset.csv")
    df = pd.read_csv(path)
    neg = df[df[LABEL_COLS].sum(axis=1) == 0].reset_index(drop=True)
    cols = features or ALL_FEATURES
    return neg[cols].to_numpy(float), neg["scene"].to_numpy()


def _score(ood_closed, ood_open):
    # ood = how out-of-distribution a chunk looks; higher -> more likely open.
    # threshold set to keep KEEP of the closed chunks -> reject the rest.
    thr = np.percentile(ood_closed, 100 * KEEP)
    y = np.r_[np.zeros(len(ood_closed)), np.ones(len(ood_open))]
    auroc = roc_auc_score(y, np.r_[ood_closed, ood_open])
    caught = np.mean(ood_open > thr)
    return caught, auroc, thr


def softmax_detector(name, Xc, yc, gc, Xo, tag):
    """Max-softmax abstention for a fitted classifier saved by main.py."""
    path = os.path.join(ARTIFACTS, f"{name}_{tag}.joblib")
    if not os.path.exists(path):
        print(f"[{name}] no fitted model at {path} - run: python main.py {name} --features {tag}")
        return
    clf = joblib.load(path)

    # confidence out-of-sample on closed, direct on open; low top-prob = unfamiliar
    _, p_closed = loso_oof(clf, Xc, yc, gc, proba=True)
    p_open = clf.predict_proba(Xo)
    caught, auroc, _ = _score(-p_closed.max(1), -p_open.max(1))

    routed = np.bincount(clf.predict(Xo), minlength=3)
    print(f"[{name}] max-softmax  AUROC {auroc:.3f}  catches {caught*100:.0f}% of negatives")
    share = "  ".join(f"{c} {routed[i] / routed.sum() * 100:.0f}%" for i, c in enumerate(CLASSES))
    print(f"       forced routing: {share}")


def distance_detector(Xc, gc, Xo, scenes):
    """kNN distance abstention: mean gap to the 5 nearest training chunks."""
    # closed distances leave-one-set-out - a chunk must not see its own set,
    # or same-DJ near-duplicate chunks collapse its distance toward zero and
    # the threshold with it (that inflation was the earlier 82% artefact).
    d_closed = np.empty(len(Xc))
    for tr, te in LeaveOneGroupOut().split(Xc, groups=gc):
        sc = StandardScaler().fit(Xc[tr])
        nn = NearestNeighbors(n_neighbors=5, metric="manhattan").fit(sc.transform(Xc[tr]))
        d_closed[te] = nn.kneighbors(sc.transform(Xc[te]))[0].mean(1)

    # open chunks scored against the full training set, as deployment would
    sc = StandardScaler().fit(Xc)
    nn = NearestNeighbors(n_neighbors=5, metric="manhattan").fit(sc.transform(Xc))
    d_open = nn.kneighbors(sc.transform(Xo))[0].mean(1)

    caught, auroc, thr = _score(d_closed, d_open)
    print(f"[knn] distance     AUROC {auroc:.3f}  catches {caught*100:.0f}% of negatives")
    for s in np.unique(scenes):
        m = scenes == s
        print(f"       {s:10s} {np.mean(d_open[m] > thr) * 100:3.0f}%  (n={m.sum()})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="rhythm",
                    help="column set to score (default: rhythm, the Phase 3.5 pick). "
                         "'all' uses every feature and is the harder, more honest test "
                         "since pruning to rhythm-only was tuned for closed-set macro-F1, "
                         "not for open-set separability.")
    args = ap.parse_args()

    cols = FEATURE_SETS[args.features]
    Xc, yc, gc = load_closed_set(features=cols)
    Xo, scenes = load_open_set(features=cols)
    for name in ("rf", "svm"):
        softmax_detector(name, Xc, yc, gc, Xo, tag=args.features)
    distance_detector(Xc, gc, Xo, scenes)


if __name__ == "__main__":
    main()