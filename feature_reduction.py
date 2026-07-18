"""
Phase 3.5 - grouped importance + drop-and-retrain feature reduction.
Reuses the Phase-2 harness, so every number is comparable to the Phase-3 leaderboard.

  python feature_reduction.py blocks   # rhythm/timbre/chroma/bpm_abs ablation (the confound test)
  python feature_reduction.py lofo     # leave-one-feature-out importance, ranked
  python feature_reduction.py prune    # drop the audit-inert features, verify pruned set vs rf reference
"""
import sys
from sklearn.ensemble import RandomForestClassifier

from validation import (load_closed_set, loso_oof, macro_f1, evaluate,
                        ALL_FEATURES, FEATURE_BLOCKS)


def rf():
    # same config as random_forest.py -> comparable to the Phase-3 reference
    return RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1)


def score(features):
    X, y, g = load_closed_set(features=features)
    return macro_f1(y, loso_oof(rf(), X, y, g))


def blocks():
    print(f"full ({len(ALL_FEATURES)}): {score(ALL_FEATURES):.3f}")
    for name, cols in FEATURE_BLOCKS.items():
        print(f"  {name:7s}-only ({len(cols):2d}): {score(cols):.3f}")
    rt = FEATURE_BLOCKS['rhythm'] + FEATURE_BLOCKS['timbre']
    print(f"  rhythm+timbre ({len(rt)}): {score(rt):.3f}")


def lofo():
    base = score(ALL_FEATURES)
    drops = {f: base - score([c for c in ALL_FEATURES if c != f]) for f in ALL_FEATURES}
    print(f"full macro-F1 {base:.3f}\nmacro-F1 lost by removing each feature "
          f"(higher = more important; correlated twins look falsely low):")
    for f, d in sorted(drops.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {f:26s} {d:+.4f}")
    return drops


# 17 features the Phase-1 audit flagged inert (chroma bins + absolute-BPM block)
DEAD = ([f"chroma_cqt_mean_{i}" for i in range(12)]
        + ["tempo_peak1_bpm", "tempo_peak2_bpm", "tempo_peak3_bpm",
           "beat_bpm", "librosa_tempo"])


def prune(kept, label):
    print(f"{label}: {len(kept)} features kept ({len(ALL_FEATURES) - len(kept)} dropped)\n"
          f"reference (rf, all 58): macro-F1 0.975 (CI 0.941-0.994)")
    X, y, g = load_closed_set(features=kept)
    evaluate(y, loso_oof(rf(), X, y, g), g, name=label, plot=False)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "prune"
    {
        "blocks": blocks,
        "lofo": lofo,
        "prune": lambda: prune(FEATURE_BLOCKS["rhythm"], "rf_rhythm12"),
    }[cmd]()
