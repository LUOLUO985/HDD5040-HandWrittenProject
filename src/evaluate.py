"""Evaluate both trained models on the SAME untouched official test set.

Metrics: accuracy, macro precision / recall / F1, weighted F1, top-5 accuracy,
per-class precision / recall / F1 / support, confusion matrices, error samples,
training and inference timing, model complexity.
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, top_k_accuracy_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_classical import extract_hog
from train_cnn import HandwrittenCNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
ART = os.path.join(ROOT, "artifacts")

# Logistic scores -> softmax probabilities


def softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def svm_scores(model_bundle, images, batch=4000):
    """Return SVC decision scores (n, 47) for raw uint8 images."""
    svm = model_bundle["svm"]
    scaler = model_bundle["scaler"]
    hp = model_bundle["hog_params"]
    scores = []
    t0 = time.time()
    for i in range(0, len(images), batch):
        F = extract_hog(images[i:i + batch], cell=hp["cell"], orientations=hp["orientations"])
        Fs = scaler.transform(F)
        scores.append(svm.decision_function(Fs))
    t = time.time() - t0
    return np.concatenate(scores), t


def cnn_scores(model, images, mean, std, batch=1024):
    x = torch.from_numpy(images).float().div_(255.0).sub_(mean).div_(std).unsqueeze(1)
    logits = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(x), batch):
            logits.append(model(x[i:i + batch]))
    t = time.time() - t0
    return torch.cat(logits).numpy(), t


def summarize(y_true, scores, mapping, name):
    probs = softmax(scores)
    pred = scores.argmax(1)
    acc = accuracy_score(y_true, pred)
    top3 = top_k_accuracy_score(y_true, probs, k=3, labels=np.arange(47))
    top5 = top_k_accuracy_score(y_true, probs, k=5, labels=np.arange(47))
    prec = precision_score(y_true, pred, average="macro", zero_division=0)
    rec = recall_score(y_true, pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, pred, average="macro", zero_division=0)
    wf1 = f1_score(y_true, pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=np.arange(47))
    per_class = []
    for c in range(47):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per_class.append({"class": mapping[c], "precision": float(p),
                          "recall": float(r), "f1": float(f), "support": int(cm[c].sum())})
    print(f"[{name}] acc={acc:.4f} top3={top3:.4f} top5={top5:.4f} "
          f"macro P/R/F1={prec:.4f}/{rec:.4f}/{f1:.4f} weightedF1={wf1:.4f}")
    return {
        "accuracy": float(acc), "top3_accuracy": float(top3), "top5_accuracy": float(top5),
        "macro_precision": float(prec), "macro_recall": float(rec), "macro_f1": float(f1),
        "weighted_f1": float(wf1),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }, pred, probs


def main():
    d = np.load(os.path.join(PROC, "emnist_balanced_split.npz"), allow_pickle=True)
    mapping = d["mapping"].tolist()
    with open(os.path.join(PROC, "preprocessing_stats.json")) as f:
        stats = json.load(f)
    X_test, y_test = d["X_test"], d["y_test"]
    X_val, y_val = d["X_val"], d["y_val"]

    # ---------------- SVM ----------------
    svm_bundle = joblib.load(os.path.join(ART, "svm_model.joblib"))
    with open(os.path.join(ART, "svm_meta.json")) as f:
        svm_meta = json.load(f)
    # Use SVC.predict for validation so this value matches train_classical.py.
    # decision_function is retained for ranking/test probabilities below.
    t_val = time.time()
    hp = svm_bundle["hog_params"]
    F_val = extract_hog(
        X_val,
        cell=hp["cell"],
        orientations=hp["orientations"],
    )
    svm_val_pred = svm_bundle["svm"].predict(
        svm_bundle["scaler"].transform(F_val)
    )
    svm_val_time = time.time() - t_val
    svm_val_acc = float(accuracy_score(y_val, svm_val_pred))
    print(f"SVM val acc={svm_val_acc:.4f} time={svm_val_time:.1f}s")
    svm_scores_test, svm_test_time = svm_scores(svm_bundle, X_test)
    np.save(os.path.join(ART, "svm_test_scores.npy"), svm_scores_test.astype(np.float32))
    svm_res, svm_pred, svm_probs = summarize(y_test, svm_scores_test, mapping, "SVM")
    svm_res.update({
        "val_accuracy": svm_val_acc,
        "test_infer_time_s": float(svm_test_time),
        "test_ms_per_image": float(svm_test_time / len(X_test) * 1000),
        "n_support_vectors": svm_meta["n_support_vectors"],
        "train_time_s": svm_meta["train_time_s"],
    })
    svm_model_size_mb = os.path.getsize(os.path.join(ART, "svm_model.joblib")) / 1e6
    svm_res["model_file_size_mb"] = float(svm_model_size_mb)

    # ---------------- CNN ----------------
    with open(os.path.join(ART, "cnn_meta.json")) as f:
        cnn_meta = json.load(f)
    channels = tuple(int(c) for c in cnn_meta["channels"].split(","))
    model = HandwrittenCNN(channels=channels, fc_dim=cnn_meta["fc_dim"],
                           dropout=cnn_meta["dropout"])
    model.load_state_dict(torch.load(os.path.join(ART, cnn_meta["state_dict_file"]),
                                     map_location="cpu", weights_only=True))
    model.eval()
    torch.set_num_threads(2)
    mean, std = stats["train_pixel_mean"], stats["train_pixel_std"]

    # inference timing: batch
    cnn_scores_val, cnn_val_time = cnn_scores(model, X_val, mean, std)
    cnn_val_acc = float(accuracy_score(y_val, cnn_scores_val.argmax(1)))
    print(f"CNN val acc={cnn_val_acc:.4f} time={cnn_val_time:.1f}s")
    cnn_scores_test, cnn_test_time = cnn_scores(model, X_test, mean, std)
    np.save(os.path.join(ART, "cnn_test_scores.npy"), cnn_scores_test.astype(np.float32))
    cnn_res, cnn_pred, cnn_probs = summarize(y_test, cnn_scores_test, mapping, "CNN")
    # single-image latency
    single_times = []
    for i in range(200):
        t0 = time.time()
        cnn_scores(model, X_test[i:i + 1], mean, std)
        single_times.append(time.time() - t0)
    cnn_res.update({
        "val_accuracy": cnn_val_acc,
        "test_infer_time_s": float(cnn_test_time),
        "test_ms_per_image": float(cnn_test_time / len(X_test) * 1000),
        "single_image_latency_ms": float(np.median(single_times) * 1000),
        "params": cnn_meta["params"],
        "train_time_s": cnn_meta["total_train_time_s"],
        "avg_epoch_time_s": cnn_meta["avg_epoch_time_s"],
        "best_epoch": cnn_meta["best_epoch"],
        "model_file_size_mb": float(os.path.getsize(os.path.join(ART, cnn_meta["state_dict_file"])) / 1e6),
    })
    svm_single = []
    for i in range(50):
        t0 = time.time()
        svm_scores(svm_bundle, X_test[i:i + 1])
        svm_single.append(time.time() - t0)
    svm_res["single_image_latency_ms"] = float(np.median(svm_single) * 1000)

    out = {"svm": svm_res, "cnn": cnn_res,
           "classes": mapping,
           "n_test": int(len(y_test))}
    with open(os.path.join(ART, "test_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    np.save(os.path.join(ART, "svm_test_pred.npy"), svm_pred)
    np.save(os.path.join(ART, "cnn_test_pred.npy"), cnn_pred)

    # Error analysis: indices where either model is wrong
    err_svm = np.where(svm_pred != y_test)[0]
    err_cnn = np.where(cnn_pred != y_test)[0]
    both = np.intersect1d(err_svm, err_cnn)
    only_svm = np.setdiff1d(err_svm, err_cnn)
    only_cnn = np.setdiff1d(err_cnn, err_svm)
    print(f"errors: SVM={len(err_svm)} CNN={len(err_cnn)} both={len(both)} "
          f"only_SVM={len(only_svm)} only_CNN={len(only_cnn)}")
    np.savez(os.path.join(ART, "error_indices.npz"), err_svm=err_svm,
             err_cnn=err_cnn, both=both, only_svm=only_svm, only_cnn=only_cnn)
    summary = {k: out[k] for k in ["svm", "cnn"]}
    for m in summary:
        summary[m].pop("confusion_matrix"); summary[m].pop("per_class")
    with open(os.path.join(ART, "comparison_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
