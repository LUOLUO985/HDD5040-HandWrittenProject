"""Custom CNN for EMNIST Balanced (47-class handwritten character recognition).

The network is defined from scratch in PyTorch using only basic components
(Conv2d, BatchNorm2d, ReLU, MaxPool2d, Dropout, Linear).  No pre-built or
pretrained architecture is used.

Architecture (input 1 x 28 x 28):
  Block 1 : Conv3x3(1->24) - BN - ReLU
            Conv3x3(24->24) - BN - ReLU
            MaxPool2x2                                  -> 24 x 14 x 14
  Block 2 : Conv3x3(24->48) - BN - ReLU
            Conv3x3(48->48) - BN - ReLU
            MaxPool2x2                                  -> 48 x 7 x 7
  Block 3 : Conv3x3(48->96) - BN - ReLU
            Conv3x3(96->96) - BN - ReLU
            MaxPool2x2                                  -> 96 x 3 x 3
  Head    : Flatten (864) - Dropout(p) - Linear(864->256) - BN - ReLU
            - Dropout(p) - Linear(256->47)

Training:
  - Only the training subset is augmented (online, per batch): random affine
    (rotation +-10 deg, translation +-2 px, scale 0.9-1.1) + random erasing.
  - Validation and test images are only normalized with train statistics.
  - AdamW + cosine annealing; best checkpoint chosen by validation accuracy.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
ART = os.path.join(ROOT, "artifacts")
os.makedirs(ART, exist_ok=True)

SEED = 42


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class HandwrittenCNN(nn.Module):
    """Custom convolutional network for 28x28 grayscale character images."""

    def __init__(self, channels=(24, 48, 96), fc_dim=256, dropout=0.4):
        super().__init__()
        c1, c2, c3 = channels
        self.block1 = ConvBlock(1, c1)
        self.block2 = ConvBlock(c1, c2)
        self.block3 = ConvBlock(c2, c3)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3 * 3 * 3, fc_dim),
            nn.BatchNorm1d(fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, 47),
        )

    def forward(self, x):
        x = self.pool(self.block1(x))   # 28 -> 14
        x = self.pool(self.block2(x))   # 14 -> 7
        x = self.pool(self.block3(x))   # 7  -> 3
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# Training-only augmentation (basic tensor ops, no external libraries)
# ----------------------------------------------------------------------------
def random_affine(x, max_rot=10.0, max_trans=2.0, scale_jitter=0.1):
    """Random rotation/translation/scale applied to a whole batch."""
    b = x.size(0)
    angle = (torch.rand(b) * 2 - 1) * (max_rot * math.pi / 180.0)
    tx = (torch.rand(b) * 2 - 1) * (max_trans / 14.0)
    ty = (torch.rand(b) * 2 - 1) * (max_trans / 14.0)
    scale = 1.0 + (torch.rand(b) * 2 - 1) * scale_jitter
    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                         align_corners=False)


def random_erasing(x, p=0.25, area=(0.02, 0.15)):
    """Cutout-style random erasing: replaces a small rectangle with zeros."""
    b, c, h, w = x.shape
    out = x.clone()
    for i in range(b):
        if torch.rand(1).item() < p:
            target = torch.rand(1).item() * (area[1] - area[0]) + area[0]
            aspect = math.exp(torch.empty(1).uniform_(math.log(0.3), math.log(3.3)).item())
            eh = int(round(math.sqrt(target * h * w * aspect)))
            ew = int(round(math.sqrt(target * h * w / aspect)))
            if eh < h and ew < w:
                top = torch.randint(0, h - eh, (1,)).item()
                left = torch.randint(0, w - ew, (1,)).item()
                out[i, :, top:top + eh, left:left + ew] = 0.0
    return out


@torch.no_grad()
def evaluate(model, X, y, batch_size=512):
    model.eval()
    logits = []
    for i in range(0, len(X), batch_size):
        logits.append(model(X[i:i + batch_size]))
    logits = torch.cat(logits)
    loss = F.cross_entropy(logits, y).item()
    pred = logits.argmax(1).numpy()
    acc = accuracy_score(y.numpy(), pred)
    return loss, acc, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--channels", type=str, default="24,48,96")
    ap.add_argument("--fc-dim", type=int, default=256)
    ap.add_argument("--augment", type=int, default=1)
    ap.add_argument("--erasing", type=int, default=1)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--tag", type=str, default="cnn")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    d = np.load(os.path.join(PROC, "emnist_balanced_split.npz"), allow_pickle=True)
    with open(os.path.join(PROC, "preprocessing_stats.json")) as f:
        stats = json.load(f)
    mean = stats["train_pixel_mean"]
    std = stats["train_pixel_std"]

    def to_tensor(X):
        x = torch.from_numpy(X).float().div_(255.0).sub_(mean).div_(std)
        return x.unsqueeze(1)

    X_tr = to_tensor(d["X_train"]); y_tr = torch.from_numpy(d["y_train"]).long()
    X_va = to_tensor(d["X_val"]);   y_va = torch.from_numpy(d["y_val"]).long()
    print(f"train {tuple(X_tr.shape)} val {tuple(X_va.shape)} "
          f"mean={mean:.4f} std={std:.4f}", flush=True)

    channels = tuple(int(c) for c in args.channels.split(","))
    model = HandwrittenCNN(channels=channels, fc_dim=args.fc_dim, dropout=args.dropout)
    n_params = count_parameters(model)
    print(f"model params: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    n = len(X_tr)
    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "val_macro_f1": [],
               "lr": [], "epoch_time_s": []}
    best_val = 0.0
    best_state = None
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        t0 = time.time()
        running_loss, correct, seen = 0.0, 0, 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            if args.augment:
                xb = random_affine(xb)
            if args.erasing:
                xb = random_erasing(xb)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)
        scheduler.step()
        train_loss = running_loss / seen
        train_acc = correct / seen
        t_epoch = time.time() - t0

        val_loss, val_acc, val_pred = evaluate(model, X_va, y_va)
        val_f1 = f1_score(y_va.numpy(), val_pred, average="macro")
        lr_now = optimizer.param_groups[0]["lr"]
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(float(val_f1))
        history["lr"].append(lr_now)
        history["epoch_time_s"].append(t_epoch)
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val_loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} | "
              f"lr {lr_now:.2e} | {t_epoch:.1f}s", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(ART, f"{args.tag}_best.pt"))
            history["best_epoch"] = epoch
            history["best_val_acc"] = float(best_val)

    total_time = time.time() - t_start
    print(f"finished in {total_time/60:.1f} min; best val acc {best_val:.4f} "
          f"at epoch {history.get('best_epoch')}", flush=True)

    meta = vars(args).copy()
    meta.update({
        "architecture": "HandwrittenCNN: 3 ConvBlocks(2xConv3x3+BN+ReLU)+MaxPool, "
                        "Dropout+FC256+BN+ReLU+Dropout+FC47",
        "params": int(n_params),
        "best_val_acc": float(best_val),
        "best_epoch": int(history.get("best_epoch", -1)),
        "total_train_time_s": float(total_time),
        "avg_epoch_time_s": float(np.mean(history["epoch_time_s"])),
        "history": history,
        "state_dict_file": f"{args.tag}_best.pt",
    })
    with open(os.path.join(ART, f"{args.tag}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
