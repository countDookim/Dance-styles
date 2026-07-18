"""
Phase 2 - scoring harness.

Leave-One-Set-Out CV grouped by set_id, scored with macro-F1 + per-class
recall and set-level bootstrap CIs. Every later phase runs its models
through evaluate() so the numbers stay comparable. No models live here.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import f1_score, recall_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))

CLASSES = ["salsa", "bachata", "zouk"]
LABEL_COLS = ["y_salsa", "y_bachata", "y_zouk"]

# 58 features grouped into blocks (from feature_audit.csv)
FEATURE_BLOCKS = {
    "rhythm": [
        "onset_rate", "ioi_median", "ioi_iqr", "ioi_cv",
        "tempo_peak1_strength", "tempo_peak2_strength", "tempo_peak3_strength",
        "tempo_peak_ratio_21", "tempo_peak_ratio_31",
        "pulse_clarity", "beat_interval_cv", "percussive_ratio",
    ],
    "timbre": (
        [f"mfcc_mean_{i}" for i in range(1, 13)]
        + [f"mfcc_std_{i}" for i in range(1, 13)]
        + ["spectral_centroid_mean", "spectral_rolloff_mean", "rms_dynamic_variation"]
    ),
    "chroma": [f"chroma_cqt_mean_{i}" for i in range(12)] + ["chroma_flux", "chroma_entropy"],
    "bpm_abs": ["tempo_peak1_bpm", "tempo_peak2_bpm", "tempo_peak3_bpm", "beat_bpm", "librosa_tempo"],
}
ALL_FEATURES = [f for block in FEATURE_BLOCKS.values() for f in block]


def load_closed_set(path=None, features=None):
    # 33 labeled sets only; the 4 all-zero (negative) sets are Phase 4
    path = path or os.path.join(HERE, "dataset.csv")
    df = pd.read_csv(path)
    df = df[df[LABEL_COLS].sum(axis=1) == 1].reset_index(drop=True)

    cols = features or ALL_FEATURES
    X = df[cols].to_numpy(float)
    y = df[LABEL_COLS].to_numpy().argmax(1)      # 0 salsa, 1 bachata, 2 zouk
    groups = df["set_id"].to_numpy()
    return X, y, groups


def loso_oof(model, X, y, groups, proba=False):
    # one prediction per chunk, from a model that never saw its set
    cv = LeaveOneGroupOut()
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
    if not proba:
        return pred
    p = cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba")
    return pred, p


def macro_f1(yt, yp):
    return f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)


def class_recall(yt, yp):
    return recall_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0)


def bootstrap_ci(yt, yp, groups, stat, n=2000, alpha=0.05, seed=0):
    # resample whole sets, not chunks (chunks in a set aren't independent)
    rng = np.random.default_rng(seed)
    sets = np.unique(groups)
    rows = {s: np.where(groups == s)[0] for s in sets}
    vals = []
    for _ in range(n):
        pick = rng.choice(sets, len(sets), replace=True)
        idx = np.concatenate([rows[s] for s in pick])
        vals.append(stat(yt[idx], yp[idx]))
    vals = np.asarray(vals)
    lo = np.percentile(vals, 100 * alpha / 2, axis=0)
    hi = np.percentile(vals, 100 * (1 - alpha / 2), axis=0)
    return lo, hi


def plot_confusion(cm, out_dir, prefix):
    cm = np.asarray(cm)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)   # normalize per true class (row)
    paths = []
    for mat, fmt, title, tag in [
        (cm, "d", "Confusion (counts)", "counts"),
        (cm_norm, ".2f", "Confusion (normalised by true class)", "normalized"),
    ]:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max())
        ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{prefix} - {title}")
        thr = mat.max() / 2
        for i in range(3):
            for j in range(3):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > thr else "black")
        fig.colorbar(im, fraction=0.046, pad=0.04)
        fig.tight_layout()
        p = os.path.join(out_dir, f"cm_{prefix}_{tag}.png")
        fig.savefig(p, dpi=150); plt.close(fig)
        paths.append(p)
    return paths


def evaluate(yt, yp, groups, name="model", n_boot=2000, seed=0, plot=True, out_dir=None):
    yt, yp, groups = np.asarray(yt), np.asarray(yp), np.asarray(groups)
    out_dir = out_dir or HERE

    f1 = macro_f1(yt, yp)
    rec = class_recall(yt, yp)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    f1_lo, f1_hi = bootstrap_ci(yt, yp, groups, macro_f1, n_boot, seed=seed)
    r_lo, r_hi = bootstrap_ci(yt, yp, groups, class_recall, n_boot, seed=seed)

    print(f"[{name}] macro-F1 {f1:.3f}  (95% CI {f1_lo:.3f}-{f1_hi:.3f})")
    for i, c in enumerate(CLASSES):
        print(f"    recall {c:8s} {rec[i]:.3f}  (95% CI {r_lo[i]:.3f}-{r_hi[i]:.3f})")

    if plot:
        plot_confusion(cm, out_dir, name)

    return {"name": name, "macro_f1": f1, "macro_f1_ci": (f1_lo, f1_hi),
            "recall": rec, "recall_ci": (r_lo, r_hi), "confusion": cm}
