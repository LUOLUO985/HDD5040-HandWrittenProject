"""Shared inference utilities for the GUI and demos.

Loads both trained models (Custom CNN and HOG + RBF-SVM) and predicts the
class of an upright 28x28 grayscale EMNIST-style image (white ink on black).
"""
import json
import os

import joblib
import numpy as np
import torch
import torch.nn.functional as F

from train_classical import extract_hog
from train_cnn import HandwrittenCNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
ART = os.path.join(ROOT, "artifacts")


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class CharacterRecognizer:
    def __init__(self):
        with open(os.path.join(PROC, "preprocessing_stats.json")) as f:
            self.stats = json.load(f)
        self.mean = self.stats["train_pixel_mean"]
        self.std = self.stats["train_pixel_std"]
        d = np.load(os.path.join(PROC, "emnist_balanced_split.npz"), allow_pickle=True)
        self.mapping = d["mapping"].tolist()

        # CNN
        with open(os.path.join(ART, "cnn_meta.json")) as f:
            self.cnn_meta = json.load(f)
        channels = tuple(int(c) for c in self.cnn_meta["channels"].split(","))
        self.cnn = HandwrittenCNN(channels=channels, fc_dim=self.cnn_meta["fc_dim"],
                                  dropout=self.cnn_meta["dropout"])
        self.cnn.load_state_dict(torch.load(
            os.path.join(ART, self.cnn_meta["state_dict_file"]),
            map_location="cpu", weights_only=True))
        self.cnn.eval()

        # SVM
        bundle = joblib.load(os.path.join(ART, "svm_model.joblib"))
        self.svm = bundle["svm"]
        self.scaler = bundle["scaler"]
        self.hog_params = bundle["hog_params"]

    def predict(self, image28):
        """image28: uint8 (28, 28) array, white ink on black background."""
        img = np.asarray(image28, dtype=np.uint8)
        # CNN probabilities
        x = torch.from_numpy(img).float().div(255.0).sub(self.mean).div(self.std)
        x = x.unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = self.cnn(x)[0]
            cnn_probs = F.softmax(logits, dim=0).numpy()
        # SVM scores -> softmax over one-vs-one aggregated decision values
        feat = extract_hog(img[None], cell=self.hog_params["cell"],
                           orientations=self.hog_params["orientations"])
        scores = self.svm.decision_function(self.scaler.transform(feat))[0]
        svm_probs = _softmax(scores)
        return {
            "cnn_probs": cnn_probs,
            "svm_scores": scores,
            "svm_probs": svm_probs,
            "cnn_top1": int(cnn_probs.argmax()),
            "cnn_conf": float(cnn_probs.max()),
            "svm_top1": int(scores.argmax()),
            "svm_top5": [int(i) for i in np.argsort(-scores)[:5]],
            "cnn_top5": [int(i) for i in np.argsort(-cnn_probs)[:5]],
        }


def preprocess_external_image(pil_img):
    """Convert an arbitrary RGB/grayscale image to a 28x28 EMNIST-style array.

    Steps: grayscale -> auto-invert if light background -> threshold noise ->
    crop to ink bounding box -> resize to fit 20x20 -> pad to 28x28 centered
    -> centre of mass shift (as in the original MNIST pipeline).
    Returns (uint8 28x28 array, intermediate PIL image).
    """
    from PIL import Image, ImageOps

    g = ImageOps.grayscale(pil_img)
    arr = np.asarray(g).astype(np.float32)
    # Auto-invert: EMNIST has bright ink on dark background.
    if arr.mean() > 127:
        arr = 255.0 - arr
    # Normalise contrast so the brightest ink ~ 255
    if arr.max() > 0:
        arr = arr * (255.0 / arr.max())
    # Threshold to remove background haze
    arr[arr < 40] = 0
    ys, xs = np.where(arr > 40)
    if len(ys) == 0:
        return np.zeros((28, 28), dtype=np.uint8), g
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ch, cw = crop.shape
    scale = 20.0 / max(ch, cw)
    nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
    small = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), Image.LANCZOS)).astype(np.float32)
    canvas = np.zeros((28, 28), dtype=np.float32)
    y0 = (28 - nh) // 2
    x0 = (28 - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    # centre of mass shift
    total = canvas.sum()
    if total > 0:
        yy, xx = np.mgrid[0:28, 0:28]
        cy = (canvas * yy).sum() / total
        cx = (canvas * xx).sum() / total
        sy, sx = int(round(13.5 - cy)), int(round(13.5 - cx))
        canvas = np.roll(np.roll(canvas, sy, axis=0), sx, axis=1)
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    preview = Image.fromarray(out).resize((168, 168), Image.NEAREST)
    return out, preview
