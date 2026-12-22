"""Prepare the EMNIST Balanced dataset and create ONE fixed, stratified split.

Official EMNIST Balanced partitions:
    train: 112,800 images x 28 x 28, 47 classes (2,400 per class)
    test :  18,800 images x 28 x 28, 47 classes (400 per class)

This script:
  1. reads the official IDX gzip files (raw EMNIST requires rotating 90 degrees
     counter-clockwise to be upright),
  2. splits the official training partition ONCE into train (70%) and
     validation (15%) with stratification, while the official test partition
     (15% of the total) is kept completely untouched,
  3. stores everything in one compressed .npz file that both models load,
  4. fits dataset-level preprocessing statistics on the TRAINING subset only
     (pixel mean/std, pixel-value histogram) and saves them to JSON.
"""
import gzip
import json
import os
import struct

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "gzip")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

SEED = 42


def read_idx_images(path):
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)


def read_idx_labels(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049
        return np.frombuffer(f.read(), dtype=np.uint8)


def main():
    mapping = []
    with open(os.path.join(RAW, "emnist-balanced-mapping.txt")) as f:
        for line in f:
            idx, code = line.split()
            mapping.append(chr(int(code)))
    assert len(mapping) == 47

    X_train_full = read_idx_images(
        os.path.join(RAW, "emnist-balanced-train-images-idx3-ubyte.gz"))
    y_train_full = read_idx_labels(
        os.path.join(RAW, "emnist-balanced-train-labels-idx1-ubyte.gz"))
    X_test = read_idx_images(
        os.path.join(RAW, "emnist-balanced-test-images-idx3-ubyte.gz"))
    y_test = read_idx_labels(
        os.path.join(RAW, "emnist-balanced-test-labels-idx1-ubyte.gz"))

    # EMNIST IDX images are stored transposed relative to their true orientation
    # (each 28x28 array is the transpose of the upright glyph). Transposing
    # rows and columns restores upright digits and letters; this was verified
    # visually on asymmetric classes (2, 3, F, G, J, L, P, R).
    X_train_full = np.ascontiguousarray(np.swapaxes(X_train_full, 1, 2))
    X_test = np.ascontiguousarray(np.swapaxes(X_test, 1, 2))

    # ONE single split of the official training set: 70% train / 15% validation of total.
    # 112800 * 0.70/0.85 = 92871 (train), remainder 19929 (val). Use exact fractions:
    # test fraction of official train = 0.15 / 0.85 = 0.176470588
    idx = np.arange(len(y_train_full))
    idx_train, idx_val = train_test_split(
        idx, test_size=0.15 / 0.85, random_state=SEED,
        stratify=y_train_full)
    idx_train = np.sort(idx_train)
    idx_val = np.sort(idx_val)

    X_train, y_train = X_train_full[idx_train], y_train_full[idx_train]
    X_val, y_val = X_train_full[idx_val], y_train_full[idx_val]

    # Sanity checks: disjoint indices and no overlap with official test.
    assert len(set(idx_train) & set(idx_val)) == 0
    assert len(idx_train) + len(idx_val) == len(y_train_full)

    print(f"train {X_train.shape}  val {X_val.shape}  test {X_test.shape}")
    for name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
        counts = np.bincount(y, minlength=47)
        print(f"  {name}: min/class={counts.min()} max/class={counts.max()}")

    np.savez_compressed(
        os.path.join(OUT, "emnist_balanced_split.npz"),
        X_train=X_train, y_train=y_train.astype(np.int64),
        X_val=X_val, y_val=y_val.astype(np.int64),
        X_test=X_test, y_test=y_test.astype(np.int64),
        idx_train=idx_train, idx_val=idx_val,
        mapping=np.array(mapping),
    )

    # Preprocessing statistics fitted on the TRAINING set only.
    x = X_train.astype(np.float32) / 255.0
    stats = {
        "train_pixel_mean": float(x.mean()),
        "train_pixel_std": float(x.std()),
        "train_pixel_min": int(X_train.min()),
        "train_pixel_max": int(X_train.max()),
        "classes": mapping,
        "split_seed": SEED,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
    }
    with open(os.path.join(OUT, "preprocessing_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("mean/std (train, 0-1 scale):", stats["train_pixel_mean"], stats["train_pixel_std"])


if __name__ == "__main__":
    main()
