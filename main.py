"""
Phase 3 runner.

Pick one/several/all models. For each: score it with the Phase-2 harness
(LOSO CV), then refit on all 33 sets and save the fitted estimator to
artifacts/<name>.joblib for reuse. Confusion PNGs go to artifacts/ too.

  python main.py                 # all models
  python main.py rf svm          # a subset
  python main.py --list          # show model names
"""
import os
import sys
import argparse
import joblib

import models
from validation import load_closed_set, loso_oof, evaluate, ALL_FEATURES, FEATURE_BLOCKS

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(HERE, "artifacts")

# which columns to train on. "rhythm" is the Phase 3.5 pruned set (12 features,
# macro-F1 held at 0.966 vs 0.966 on all 58) - the one Phase 4/5 should use.
FEATURE_SETS = {"all": ALL_FEATURES, "rhythm": FEATURE_BLOCKS["rhythm"]}


def run(name, X, y, groups, tag):
    print(f"\n=== {name} ({tag}) ===")
    est = models.build(name)

    # score via LOSO CV
    pred = loso_oof(est, X, y, groups)
    result = evaluate(y, pred, groups, name=f"{name}_{tag}", out_dir=ARTIFACTS)

    # refit on everything and persist the fitted model
    est.fit(X, y)
    path = os.path.join(ARTIFACTS, f"{name}_{tag}.joblib")
    joblib.dump(est, path)
    print(f"    saved -> {path}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="model names, or empty for all")
    ap.add_argument("--list", action="store_true", help="list available models")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="rhythm",
                    help="column set to train on (default: rhythm, the Phase 3.5 pick)")
    args = ap.parse_args()

    if args.list:
        print("available:", ", ".join(models.names()))
        return

    chosen = args.models or models.names()
    unknown = [m for m in chosen if m not in models.names()]
    if unknown:
        sys.exit(f"unknown model(s): {unknown}. available: {models.names()}")

    os.makedirs(ARTIFACTS, exist_ok=True)
    X, y, groups = load_closed_set(features=FEATURE_SETS[args.features])

    summary = []
    for name in chosen:
        try:
            summary.append(run(name, X, y, groups, tag=args.features))
        except ImportError as e:
            print(f"    skipped {name} (missing dependency: {e.name})")

    # leaderboard
    if summary:
        print("\n=== macro-F1 leaderboard ===")
        for r in sorted(summary, key=lambda d: d["macro_f1"], reverse=True):
            lo, hi = r["macro_f1_ci"]
            print(f"  {r['name']:9s} {r['macro_f1']:.3f}  ({lo:.3f}-{hi:.3f})")


if __name__ == "__main__":
    main()