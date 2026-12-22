"""Draw the CNN architecture diagram, the system workflow diagram, and an
augmentation-examples figure for the report."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
ART = os.path.join(ROOT, "artifacts")
PROC = os.path.join(ROOT, "data", "processed")
os.makedirs(FIG, exist_ok=True)


def box(ax, x, y, w, h, text, fc, ec="#333333", fs=8.5, tc="black", bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                       fc=fc, ec=ec, lw=1.2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", wrap=True)
    return p


def arrow(ax, x0, y0, x1, y1, color="#444444"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=13, lw=1.4, color=color))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.2, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")

    c_in = "#dfe8f3"; c_conv = "#9ecae1"; c_bn = "#fdd0a2"; c_pool = "#c7e9c0"
    c_head = "#bcbddc"; c_out = "#fbb4b9"

    # input
    box(ax, 1.0, 11, 9.5, 12, "Input\n1×28×28\n(grayscale\nnormalized)", c_in, fs=8.5)
    arrow(ax, 10.7, 17, 12.2, 17)

    # Block 1
    box(ax, 12.4, 6.5, 17.5, 21, "", "#f4f7fb", ec="#6b8db3")
    ax.text(21.15, 25.6, "Block 1", ha="center", fontsize=10, fontweight="bold", color="#2b4c6f")
    box(ax, 13.4, 18.5, 15.5, 5.0, "Conv3×3, 1→24\nBN + ReLU", c_conv, fs=8)
    box(ax, 13.4, 12.2, 15.5, 5.0, "Conv3×3, 24→24\nBN + ReLU", c_conv, fs=8)
    box(ax, 13.4, 7.4, 15.5, 3.8, "MaxPool 2×2  →  24×14×14", c_pool, fs=7.8)
    arrow(ax, 21.15, 18.5, 21.15, 17.3); arrow(ax, 21.15, 12.2, 21.15, 11.3)
    arrow(ax, 30.1, 17, 31.6, 17)

    # Block 2
    box(ax, 31.8, 6.5, 17.5, 21, "", "#f4f7fb", ec="#6b8db3")
    ax.text(40.55, 25.6, "Block 2", ha="center", fontsize=10, fontweight="bold", color="#2b4c6f")
    box(ax, 32.8, 18.5, 15.5, 5.0, "Conv3×3, 24→48\nBN + ReLU", c_conv, fs=8)
    box(ax, 32.8, 12.2, 15.5, 5.0, "Conv3×3, 48→48\nBN + ReLU", c_conv, fs=8)
    box(ax, 32.8, 7.4, 15.5, 3.8, "MaxPool 2×2  →  48×7×7", c_pool, fs=7.8)
    arrow(ax, 40.55, 18.5, 40.55, 17.3); arrow(ax, 40.55, 12.2, 40.55, 11.3)
    arrow(ax, 49.5, 17, 51.0, 17)

    # Block 3
    box(ax, 51.2, 6.5, 17.5, 21, "", "#f4f7fb", ec="#6b8db3")
    ax.text(59.95, 25.6, "Block 3", ha="center", fontsize=10, fontweight="bold", color="#2b4c6f")
    box(ax, 52.2, 18.5, 15.5, 5.0, "Conv3×3, 48→96\nBN + ReLU", c_conv, fs=8)
    box(ax, 52.2, 12.2, 15.5, 5.0, "Conv3×3, 96→96\nBN + ReLU", c_conv, fs=8)
    box(ax, 52.2, 7.4, 15.5, 3.8, "MaxPool 2×2  →  96×3×3", c_pool, fs=7.8)
    arrow(ax, 59.95, 18.5, 59.95, 17.3); arrow(ax, 59.95, 12.2, 59.95, 11.3)
    arrow(ax, 68.9, 17, 70.4, 17)

    # Head
    box(ax, 70.6, 6.5, 16.5, 21, "", "#f4f7fb", ec="#8c7bb3")
    ax.text(78.85, 25.6, "Classifier head", ha="center", fontsize=10, fontweight="bold", color="#4a3a75")
    box(ax, 71.6, 18.5, 14.5, 5.0, "Flatten → 864\nDropout (p=0.4)", c_head, fs=8)
    box(ax, 71.6, 12.2, 14.5, 5.0, "Linear 864→256\nBN + ReLU + Dropout", c_head, fs=8)
    box(ax, 71.6, 7.4, 14.5, 3.8, "Linear 256→47  (logits)", c_head, fs=7.8)
    arrow(ax, 78.85, 18.5, 78.85, 17.3); arrow(ax, 78.85, 12.2, 78.85, 11.3)
    arrow(ax, 87.3, 17, 88.8, 17)
    box(ax, 89.0, 11, 10.0, 12, "Softmax\n47 classes\n\n0–9, A–Z,\na b d e f\ng h n q r t", c_out, fs=8)

    ax.text(50, 2.2,
            "Total trainable parameters: 395,623  ·  Receptive field grows from 5×5 (Block 1) to the full 28×28 input at the head  ·  "
            "BatchNorm2d after every convolution, BatchNorm1d before the first ReLU of the head",
            ha="center", fontsize=8.2, color="#444444")
    ax.text(50, 31.8, "Custom CNN architecture (HandwrittenCNN) — defined from scratch in PyTorch",
            ha="center", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cnn_architecture.png"))
    plt.close(fig)


def fig_workflow():
    fig, ax = plt.subplots(figsize=(13.2, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")

    c1 = "#dfe8f3"; c2 = "#9ecae1"; c3 = "#fdae6b"; c4 = "#c7e9c0"; c5 = "#bcbddc"
    box(ax, 0.5, 19, 12.5, 9, "EMNIST Balanced\n112,800 train\n18,800 test", c1, fs=7.8)
    box(ax, 15.5, 19, 15.5, 9, "One stratified split\n(seed = 42)\ntrain 92,894 / val 19,906", c2, fs=7.8)
    box(ax, 33.5, 18, 27, 11,
        "Shared fixed split file\nemnist_balanced_split.npz\ntrain 70% · val 15% · test 15%", c4, fs=8)
    box(ax, 64.5, 23.5, 16, 7.2, "Branch A\nHOG(324) + RBF-SVM\nvalidation tuning of C, γ", c3, fs=7.8)
    box(ax, 64.5, 9.0, 16, 7.2, "Branch B\nCustom CNN\n(16 epochs, AdamW)", c5, fs=7.8)
    box(ax, 83.5, 13.5, 16, 13, "Final evaluation\non official test set\n• Accuracy, macro P/R/F1\n• Confusion matrices\n• Top-k, timing, size", c1, fs=7.8)
    box(ax, 22.0, 1.5, 38, 8.0,
        "GUI (Tkinter): draw a character or load an image\n→ preprocess to 28×28 → run both models\n→ show predicted class and top-5 probabilities", "#ffe7a3", fs=8)

    arrow(ax, 13.2, 23.5, 15.3, 23.5)
    arrow(ax, 31.2, 23.5, 33.3, 23.5)
    arrow(ax, 60.7, 25.5, 64.3, 27.0)
    arrow(ax, 60.7, 21.5, 64.3, 13.0)
    arrow(ax, 80.7, 27.0, 83.3, 23.5)
    arrow(ax, 80.7, 12.5, 83.3, 17.0)
    arrow(ax, 47, 17.8, 47, 9.8)
    arrow(ax, 80.7, 9.0, 83.3, 4.5)
    arrow(ax, 60.2, 5.5, 64.3, 12.0)
    ax.text(81.5, 1.8, "saved models:\ncnn_best.pt · svm_model.joblib", fontsize=7.2, ha="center",
            color="#444444")
    ax.text(50, 32.4, "Project workflow: one dataset split is shared by both models and the GUI",
            ha="center", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_workflow.png"))
    plt.close(fig)


def fig_augmentation():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from train_cnn import random_affine, random_erasing
    torch.manual_seed(7)
    d = np.load(os.path.join(PROC, "emnist_balanced_split.npz"))
    with open(os.path.join(PROC, "preprocessing_stats.json")) as f:
        st = json.load(f)
    mean, std = st["train_pixel_mean"], st["train_pixel_std"]
    # choose 6 samples of different classes
    classes = [0, 2, 7, 10, 18, 41]
    idx = [np.where(d["y_train"] == c)[0][0] for c in classes]
    x = torch.from_numpy(d["X_train"][idx]).float().div_(255.0).sub_(mean).div_(std).unsqueeze(1)
    fig, axes = plt.subplots(3, 6, figsize=(9.5, 5.0))
    for j in range(6):
        axes[0, j].imshow(d["X_train"][idx[j]], cmap="gray_r", vmin=0, vmax=255)
        axes[0, j].set_title(f"original '{d['mapping'][classes[j]]}'", fontsize=8)
        for r in (1, 2):
            xa = random_affine(x[j:j + 1])
            if r == 2:
                xa = random_erasing(xa, p=1.0)
            img = xa[0, 0].numpy() * std + mean
            axes[r, j].imshow(np.clip(img, 0, 1), cmap="gray_r", vmin=0, vmax=1)
        axes[1, j].set_title("affine", fontsize=8)
        axes[2, j].set_title("affine + erasing", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Training-only online augmentation examples (random rotation ±10°, shift ±2 px, scale 0.9–1.1, cutout)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_augmentation.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_workflow()
    fig_augmentation()
    print("diagrams written")
