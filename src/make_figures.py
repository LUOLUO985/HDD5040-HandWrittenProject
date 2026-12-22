"""Generate all figures and summary tables for the report.

Reads artifacts produced by train_cnn.py / train_classical.py / evaluate.py.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
ART = os.path.join(ROOT, "artifacts")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3,
})


def fig_dataset_overview(d, mapping):
    X, y = d["X_train"], d["y_train"]
    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(5, 11)
    # 47 class samples
    for i in range(47):
        r, c = divmod(i, 10)
        ax = fig.add_subplot(gs[r, c])
        idx = np.where(y == i)[0][0]
        ax.imshow(X[idx], cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(mapping[i], fontsize=9, pad=2)
        ax.axis("off")
    # right panel: class counts
    ax = fig.add_subplot(gs[:, 10])
    counts = np.bincount(y, minlength=47)
    ax.barh(np.arange(47), counts, color="#4c72b0", height=0.8)
    ax.set_yticks(np.arange(0, 47, 5))
    ax.set_yticklabels([mapping[i] for i in range(0, 47, 5)], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.15)
    ax.set_xlabel("Training images / class")
    ax.set_title("Class balance", fontsize=9)
    ax.tick_params(axis="x", labelsize=7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.suptitle("EMNIST Balanced: one training example per class (47 classes) and class counts", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dataset_samples.png"))
    plt.close(fig)

    # pixel intensity distribution (training set only)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist(X.ravel(), bins=51, range=(0, 255), color="#55a868", edgecolor="white")
    ax.set_xlabel("Pixel intensity (0-255)")
    ax.set_ylabel("Count (log scale)")
    ax.set_yscale("log")
    ax.set_title("Training-set pixel intensity distribution (background-dominated)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_pixel_hist.png"))
    plt.close(fig)


def fig_learning_curves(meta):
    h = meta["history"]
    ep = np.array(h["epoch"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.plot(ep, h["train_loss"], "o-", label="Train loss", color="#4c72b0")
    ax.plot(ep, h["val_loss"], "s-", label="Validation loss", color="#c44e52")
    ax.axvline(meta["best_epoch"], color="gray", ls="--", lw=1)
    ax.annotate(f"best epoch {meta['best_epoch']}", xy=(meta["best_epoch"], max(h["val_loss"])),
                xytext=(4, -10), textcoords="offset points", fontsize=8, color="gray")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss")
    ax.set_title("(a) Loss curves"); ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(ep, np.array(h["train_acc"]) * 100, "o-", label="Train accuracy", color="#4c72b0")
    ax.plot(ep, np.array(h["val_acc"]) * 100, "s-", label="Validation accuracy", color="#c44e52")
    ax.plot(ep, np.array(h["val_macro_f1"]) * 100, "^--", label="Validation macro-F1", color="#8172b2")
    ax.axvline(meta["best_epoch"], color="gray", ls="--", lw=1)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Percent")
    ax.set_title("(b) Accuracy curves"); ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(ep, h["lr"], "o-", color="#55a868")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Learning rate")
    ax.set_title("(c) Cosine learning-rate schedule")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_learning_curves.png"))
    plt.close(fig)


def plot_confusion(cm, mapping, title, path, normalize=False):
    cm = np.array(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9.2, 8.0))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(np.arange(47)); ax.set_yticks(np.arange(47))
    ax.set_xticklabels(mapping, fontsize=6.5)
    ax.set_yticklabels(mapping, fontsize=6.5)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(title, fontsize=11)
    ax.grid(False)
    if not normalize:
        for i in range(47):
            for j in range(47):
                if cm[i, j] > 0 and i != j:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=4.8, color="#333")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Row-normalised proportion" if normalize else "Count")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_per_class(res, mapping):
    per = pd.DataFrame(res["per_class"])
    # sorted by F1
    order = per.sort_values("f1").index
    fig, ax = plt.subplots(figsize=(13, 4.0))
    x = np.arange(47)
    w = 0.38
    ax.bar(x - w / 2, per.loc[order, "f1"], width=w, label="CNN F1", color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels(per.loc[order, "class"], fontsize=8)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("F1 score (CNN)")
    ax.set_xlabel("Class (sorted by CNN F1)")
    ax.set_title("CNN class-wise F1 score on the test set")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cnn_per_class_f1.png"))
    plt.close(fig)


def fig_model_comparison(summary):
    svm, cnn = summary["svm"], summary["cnn"]
    labels = ["Accuracy", "Top-3 acc", "Top-5 acc", "Macro precision", "Macro recall", "Macro F1"]
    keys = ["accuracy", "top3_accuracy", "top5_accuracy", "macro_precision", "macro_recall", "macro_f1"]
    a = [svm[k] * 100 for k in keys]
    b = [cnn[k] * 100 for k in keys]
    x = np.arange(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    r1 = ax.bar(x - w / 2, a, w, label="HOG + RBF-SVM", color="#dd8452")
    r2 = ax.bar(x + w / 2, b, w, label="Custom CNN", color="#4c72b0")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Percent")
    ax.set_ylim(80, 102)
    ax.set_title("Test-set metric comparison (same split, same evaluation)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_model_comparison.png"))
    plt.close(fig)


def fig_error_gallery(d, indices, pred, mapping, path, title):
    """Show misclassified images with true -> predicted labels."""
    X, y = d["X_test"], d["y_test"]
    n = min(len(indices), 24)
    if n == 0:
        return
    fig, axes = plt.subplots(3, 8, figsize=(11, 4.6))
    for i, ax in enumerate(axes.flat):
        if i < n:
            idx = indices[i]
            ax.imshow(X[idx], cmap="gray_r", vmin=0, vmax=255)
            ax.set_title(f"{mapping[y[idx]]}→{mapping[pred[idx]]}", fontsize=10, color="#c44e52")
        ax.axis("off")
    fig.suptitle(title, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_time_complexity(summary):
    svm, cnn = summary["svm"], summary["cnn"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    # training time
    axes[0].bar(["HOG+RBF-SVM", "Custom CNN"], [svm["train_time_s"], cnn["train_time_s"]],
                color=["#dd8452", "#4c72b0"])
    axes[0].set_ylabel("Seconds")
    axes[0].set_title("(a) Training time")
    for i, v in enumerate([svm["train_time_s"], cnn["train_time_s"]]):
        axes[0].text(i, v, f"{v:.0f}s", ha="center", va="bottom", fontsize=9)
    # inference latency per image (batch)
    axes[1].bar(["HOG+RBF-SVM", "Custom CNN"], [svm["test_ms_per_image"], cnn["test_ms_per_image"]],
                color=["#dd8452", "#4c72b0"])
    axes[1].set_ylabel("Milliseconds / image")
    axes[1].set_title("(b) Test-set inference time per image")
    for i, v in enumerate([svm["test_ms_per_image"], cnn["test_ms_per_image"]]):
        axes[1].text(i, v, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9)
    # single-image latency
    axes[2].bar(["HOG+RBF-SVM", "Custom CNN"], [svm["single_image_latency_ms"], cnn["single_image_latency_ms"]],
                color=["#dd8452", "#4c72b0"])
    axes[2].set_ylabel("Milliseconds")
    axes[2].set_title("(c) Single-image latency (median)")
    for i, v in enumerate([svm["single_image_latency_ms"], cnn["single_image_latency_ms"]]):
        axes[2].text(i, v, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_time_complexity.png"))
    plt.close(fig)


def main():
    d = np.load(os.path.join(PROC, "emnist_balanced_split.npz"), allow_pickle=True)
    mapping = d["mapping"].tolist()
    with open(os.path.join(ART, "test_results.json")) as f:
        res = json.load(f)
    with open(os.path.join(ART, "cnn_meta.json")) as f:
        cnn_meta = json.load(f)
    with open(os.path.join(ART, "comparison_summary.json")) as f:
        summary = json.load(f)

    if not os.path.exists(os.path.join(FIG, "fig_dataset_samples.png")):
        fig_dataset_overview(d, mapping)
    fig_learning_curves(cnn_meta)
    plot_confusion(res["svm"]["confusion_matrix"], mapping,
                   "HOG + RBF-SVM: confusion matrix (test set, counts)", os.path.join(FIG, "fig_cm_svm.png"))
    plot_confusion(res["svm"]["confusion_matrix"], mapping,
                   "HOG + RBF-SVM: row-normalised confusion matrix (test set)",
                   os.path.join(FIG, "fig_cm_svm_norm.png"), normalize=True)
    plot_confusion(res["cnn"]["confusion_matrix"], mapping,
                   "Custom CNN: confusion matrix (test set, counts)", os.path.join(FIG, "fig_cm_cnn.png"))
    plot_confusion(res["cnn"]["confusion_matrix"], mapping,
                   "Custom CNN: row-normalised confusion matrix (test set)",
                   os.path.join(FIG, "fig_cm_cnn_norm.png"), normalize=True)
    fig_per_class(res["cnn"], mapping)
    fig_model_comparison(summary)
    fig_time_complexity(summary)

    # error gallery for CNN: misclassified test samples (first 24)
    ei = np.load(os.path.join(ART, "error_indices.npz"))
    cnn_pred = np.load(os.path.join(ART, "cnn_test_pred.npy"))
    err_cnn = ei["err_cnn"]
    svm_pred = np.load(os.path.join(ART, "svm_test_pred.npy"))
    fig_error_gallery(d, err_cnn, cnn_pred, mapping,
                      os.path.join(FIG, "fig_error_gallery_cnn.png"),
                      "Custom CNN: examples of misclassified test images (true → predicted)")
    fig_error_gallery(d, ei["err_svm"], svm_pred, mapping,
                      os.path.join(FIG, "fig_error_gallery_svm.png"),
                      "HOG + RBF-SVM: examples of misclassified test images (true → predicted)")

    # ---- CSV tables ----
    rows = []
    for name, key in [("svm", "HOG+RBF-SVM"), ("cnn", "Custom CNN")]:
        per = res[name]["per_class"]
        for pc in per:
            rows.append({"model": key, **pc})
    pd.DataFrame(rows).to_csv(os.path.join(ART, "per_class_metrics.csv"), index=False)

    # Top confusions for CNN
    cm = np.array(res["cnn"]["confusion_matrix"])
    pairs = []
    for i in range(47):
        for j in range(47):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], mapping[i], mapping[j]))
    pairs.sort(reverse=True)
    pd.DataFrame(pairs[:20], columns=["count", "true", "predicted"]).to_csv(
        os.path.join(ART, "cnn_top_confusions.csv"), index=False)
    print("Top CNN confusions:", pairs[:10])

    # summary markdown table for the report
    with open(os.path.join(ART, "summary_table.md"), "w") as f:
        f.write("| Metric | HOG + RBF-SVM | Custom CNN |\n|---|---:|---:|\n")
        names = [("Test accuracy", "accuracy"), ("Top-3 accuracy", "top3_accuracy"),
                 ("Top-5 accuracy", "top5_accuracy"), ("Macro precision", "macro_precision"),
                 ("Macro recall", "macro_recall"), ("Macro F1", "macro_f1"),
                 ("Weighted F1", "weighted_f1"), ("Validation accuracy", "val_accuracy")]
        for label, k in names:
            f.write(f"| {label} | {res['svm'][k]*100:.2f}% | {res['cnn'][k]*100:.2f}% |\n")
        f.write(f"| Training time (s) | {res['svm']['train_time_s']:.1f} | {res['cnn']['train_time_s']:.1f} |\n")
        f.write(f"| Batch inference (ms/image) | {res['svm']['test_ms_per_image']:.3f} | {res['cnn']['test_ms_per_image']:.3f} |\n")
        f.write(f"| Single-image latency (ms) | {res['svm']['single_image_latency_ms']:.1f} | {res['cnn']['single_image_latency_ms']:.1f} |\n")
        f.write(f"| Model file size (MB) | {res['svm']['model_file_size_mb']:.1f} | {res['cnn']['model_file_size_mb']:.2f} |\n")
        f.write(f"| Parameters / support vectors | {res['svm']['n_support_vectors']:,} SVs | {res['cnn']['params']:,} params |\n")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
