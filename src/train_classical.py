"""HOG feature extraction + RBF-SVM classical pipeline.

Pipeline
  1. Feature extraction: HOG on each upright 28x28 image
       orientations=9, pixels_per_cell=(7,7), cells_per_block=(2,2),
       block_norm='L2-Hys'  ->  3 x 3 x (2 x 2 x 9) = 324 features.
  2. StandardScaler fitted on the TRAINING subset only.
  3. SVM with RBF kernel (sklearn.svm.SVC, one-vs-one, 47 classes).

Validation tuning (optional --tune):
  A stratified 12,000-image subset of the training set is used to fit a grid
  of (C, gamma); the validation subset selects the configuration.  The final
  model is then refit on the FULL training subset only (validation is not used
  for fitting, the official test set is never touched until evaluate.py).
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
ART = os.path.join(ROOT, "artifacts")
os.makedirs(ART, exist_ok=True)


def load_data():
    d = np.load(os.path.join(PROC, "emnist_balanced_split.npz"), allow_pickle=True)
    mapping = d["mapping"].tolist()
    return (d["X_train"], d["y_train"], d["X_val"], d["y_val"],
            d["X_test"], d["y_test"], mapping)


def extract_hog(images, cell=7, orientations=9):
    out = []
    for im in images:
        arr = im.astype(np.float32) / 255.0
        out.append(hog(arr, orientations=orientations,
                       pixels_per_cell=(cell, cell),
                       cells_per_block=(2, 2), block_norm="L2-Hys"))
    return np.stack(out).astype(np.float32)


def tune(F_tr, y_tr, F_va, y_va, n_sub=12000, n_val=5000):
    idx_tr, _ = train_test_split(np.arange(len(y_tr)), train_size=n_sub,
                                 random_state=42, stratify=y_tr)
    idx_va, _ = train_test_split(np.arange(len(y_va)), train_size=n_val,
                                 random_state=42, stratify=y_va)
    scaler = StandardScaler().fit(F_tr[idx_tr])
    A = scaler.transform(F_tr[idx_tr])
    B = scaler.transform(F_va[idx_va])
    rows = []
    for C in [1.0, 10.0, 50.0]:
        for g in ["scale", 0.001]:
            t = time.time()
            clf = SVC(C=C, gamma=g, kernel="rbf", cache_size=900).fit(A, y_tr[idx_tr])
            fit_s = time.time() - t
            t = time.time()
            pred = clf.predict(B)
            pred_s = time.time() - t
            acc = accuracy_score(y_va[idx_va], pred)
            f1 = f1_score(y_va[idx_va], pred, average="macro")
            print(f"  C={C:<5} gamma={g!s:<7} val_acc={acc:.4f} "
                  f"macroF1={f1:.4f} fit={fit_s:.1f}s pred={pred_s:.1f}s", flush=True)
            rows.append({"C": C, "gamma": str(g), "val_acc": float(acc),
                         "val_macro_f1": float(f1), "fit_s": float(fit_s),
                         "predict_s": float(pred_s)})
    with open(os.path.join(ART, "svm_tuning.json"), "w") as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--gamma", type=str, default="scale")
    ap.add_argument("--fit-samples", type=int, default=0,
                    help="0 = full training subset; >0 = stratified subset (quick runs)")
    args = ap.parse_args()

    X_train, y_train, X_val, y_val, X_test, y_test, mapping = load_data()

    t = time.time()
    F_train = extract_hog(X_train)
    t_train_hog = time.time() - t
    t = time.time()
    F_val = extract_hog(X_val)
    t_val_hog = time.time() - t
    print(f"HOG train {F_train.shape} ({t_train_hog:.1f}s), "
          f"val {F_val.shape} ({t_val_hog:.1f}s)", flush=True)

    if args.tune:
        tune(F_train, y_train, F_val, y_val)

    # Scaler fitted on the training subset only.
    scaler = StandardScaler().fit(F_train)
    F_train_s = scaler.transform(F_train)
    F_val_s = scaler.transform(F_val)

    if 0 < args.fit_samples < len(y_train):
        idx, _ = train_test_split(np.arange(len(y_train)), train_size=args.fit_samples,
                                  random_state=42, stratify=y_train)
    else:
        idx = np.arange(len(y_train))

    C = args.C
    gamma = args.gamma if args.gamma == "scale" else float(args.gamma)
    clf = SVC(C=C, gamma=gamma, kernel="rbf", cache_size=900, decision_function_shape="ovr")
    t = time.time()
    clf.fit(F_train_s[idx], y_train[idx])
    fit_s = time.time() - t
    print(f"Fitted SVM on {len(idx)} samples in {fit_s:.1f}s, "
          f"support vectors: {int(clf.n_support_.sum())}", flush=True)

    joblib.dump({
        "svm": clf, "scaler": scaler,
        "hog_params": {"cell": 7, "orientations": 9},
        "feat_dim": int(F_train.shape[1]),
        "n_fit_samples": int(len(idx)),
    }, os.path.join(ART, "svm_model.joblib"), compress=3)

    t = time.time()
    val_pred = clf.predict(F_val_s)
    val_pred_s = time.time() - t
    val_acc = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred, average="macro")

    meta = {
        "model": "SVC(kernel=rbf) on HOG-324 + StandardScaler",
        "C": C, "gamma": str(args.gamma),
        "n_fit_samples": int(len(idx)),
        "n_support_vectors": int(clf.n_support_.sum()),
        "feature_dim": int(F_train.shape[1]),
        "hog_train_s": float(t_train_hog),
        "hog_val_s": float(t_val_hog),
        "train_time_s": float(fit_s),
        "val_infer_time_s": float(val_pred_s),
        "val_acc": float(val_acc),
        "val_macro_f1": float(val_f1),
    }
    print(json.dumps(meta, indent=2))
    with open(os.path.join(ART, "svm_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
