"""Tkinter GUI for the EMNIST Balanced handwritten character recognition demo.

Functions:
  * draw a character on the black canvas with the mouse, or
  * load an image file (PNG / JPG / BMP) containing a handwritten digit/letter.
The GUI preprocesses the input to a 28x28 EMNIST-style image, runs BOTH the
Custom CNN and the HOG + RBF-SVM, and shows the predicted class, confidence
and top-5 class probabilities for each model.

Run:  python3 src/gui.py
"""
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageDraw, ImageTk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recognizer import CharacterRecognizer, preprocess_external_image  # noqa: E402

CANVAS_SIZE = 280      # logical drawing canvas (10x the 28x28 network input)
PREVIEW_SIZE = 168     # displayed size of the 28x28 preprocessed image
BRUSH_WIDTH = 18

BG = "#1e1e2e"
PANEL = "#282a36"
FG = "#f8f8f2"
ACCENT_CNN = "#4c72b0"
ACCENT_SVM = "#dd8452"


class RecognitionGUI:
    def __init__(self, root):
        self.root = root
        root.title("Handwritten Character Recognition — EMNIST Balanced (47 classes)")
        root.configure(bg=BG)
        root.geometry("1160x720")
        root.resizable(False, False)

        self.rec = CharacterRecognizer()
        self.canvas_img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.canvas_img)
        self.last_xy = None
        self.raw_pil = None            # PIL image of the loaded/drawn input
        self.photo_input = None
        self.photo_proc = None
        self.result = None

        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        title = tk.Label(self.root, text="Handwritten Character Recognition",
                         font=("DejaVu Sans", 18, "bold"), bg=BG, fg=FG)
        title.pack(pady=(10, 0))
        sub = tk.Label(self.root, text="EMNIST Balanced · 47 classes (digits 0–9, letters A–Z, a b d e f g h n q r t) · "
                                       "Custom CNN vs. HOG + RBF-SVM",
                       font=("DejaVu Sans", 9), bg=BG, fg="#a6adc8")
        sub.pack(pady=(0, 8))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=4)

        # ---------------- Left: input ----------------
        left = tk.Frame(body, bg=PANEL, padx=12, pady=12)
        left.pack(side="left", fill="y")
        tk.Label(left, text="1 · Input", font=("DejaVu Sans", 12, "bold"),
                 bg=PANEL, fg=FG).pack(anchor="w")
        tk.Label(left, text="Draw with the mouse (white ink on black), or load an image.",
                 font=("DejaVu Sans", 8), bg=PANEL, fg="#a6adc8").pack(anchor="w", pady=(0, 6))

        self.canvas_widget = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                       bg="black", highlightthickness=2,
                                       highlightbackground="#6272a4", cursor="pencil")
        self.canvas_widget.pack()
        self.canvas_widget.bind("<ButtonPress-1>", self.on_press)
        self.canvas_widget.bind("<B1-Motion>", self.on_drag)
        self.canvas_widget.bind("<ButtonRelease-1>", self.on_release)

        btns = tk.Frame(left, bg=PANEL)
        btns.pack(fill="x", pady=(8, 0))
        tk.Button(btns, text="Recognize", command=self.recognize,
                  bg="#50fa7b", fg="#1e1e2e", font=("DejaVu Sans", 10, "bold"),
                  relief="flat", padx=14, pady=5).pack(side="left")
        tk.Button(btns, text="Clear", command=self.clear_canvas,
                  bg="#6272a4", fg="white", font=("DejaVu Sans", 10),
                  relief="flat", padx=14, pady=5).pack(side="left", padx=6)
        tk.Button(btns, text="Load Image…", command=self.load_image,
                  bg="#6272a4", fg="white", font=("DejaVu Sans", 10),
                  relief="flat", padx=10, pady=5).pack(side="left")

        # ---------------- Middle: previews ----------------
        mid = tk.Frame(body, bg=PANEL, padx=12, pady=12)
        mid.pack(side="left", fill="y", padx=(12, 0))
        tk.Label(mid, text="2 · Preprocessing", font=("DejaVu Sans", 12, "bold"),
                 bg=PANEL, fg=FG).pack(anchor="w")
        tk.Label(mid, text="Input image", font=("DejaVu Sans", 8), bg=PANEL,
                 fg="#a6adc8").pack(anchor="w", pady=(8, 2))
        self.input_label = tk.Label(mid, bg="black", width=168, height=168)
        self.input_label.pack()
        tk.Label(mid, text="28×28 normalised (model input)", font=("DejaVu Sans", 8),
                 bg=PANEL, fg="#a6adc8").pack(anchor="w", pady=(10, 2))
        self.proc_label = tk.Label(mid, bg="black", width=PREVIEW_SIZE, height=PREVIEW_SIZE)
        self.proc_label.pack()
        tk.Label(mid, text="grayscale → crop to ink → resize 20×20\n→ pad 28×28 → centre of mass",
                 font=("DejaVu Sans", 8), bg=PANEL, fg="#a6adc8", justify="left").pack(anchor="w", pady=(6, 0))

        # ---------------- Right: results ----------------
        right = tk.Frame(body, bg=PANEL, padx=12, pady=12)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        tk.Label(right, text="3 · Prediction results", font=("DejaVu Sans", 12, "bold"),
                 bg=PANEL, fg=FG).pack(anchor="w")

        self.cnn_panel = self._make_model_panel(right, "Custom CNN", ACCENT_CNN)
        self.svm_panel = self._make_model_panel(right, "HOG + RBF-SVM", ACCENT_SVM)

        self.status = tk.Label(self.root, text="Ready. Draw a character or load an image, then press Recognize.",
                               font=("DejaVu Sans", 9), bg=BG, fg="#a6adc8")
        self.status.pack(pady=(2, 8))

    def _make_model_panel(self, parent, name, accent):
        frame = tk.Frame(parent, bg="#21222c", padx=10, pady=8)
        frame.pack(fill="x", pady=(10, 0))
        head = tk.Frame(frame, bg="#21222c")
        head.pack(fill="x")
        tk.Label(head, text=name, font=("DejaVu Sans", 11, "bold"), bg="#21222c", fg=accent).pack(side="left")
        pred = tk.Label(head, text="—", font=("DejaVu Sans", 30, "bold"), bg="#21222c", fg=FG, width=2)
        pred.pack(side="right")
        conf = tk.Label(head, text="confidence —", font=("DejaVu Sans", 9), bg="#21222c", fg="#a6adc8")
        conf.pack(side="right", padx=8)
        bars = tk.Canvas(frame, width=330, height=132, bg="#21222c", highlightthickness=0)
        bars.pack(anchor="w", pady=(4, 0))
        return {"frame": frame, "pred": pred, "conf": conf, "bars": bars, "accent": accent, "name": name}

    # ------------------------------------------------------------- drawing
    def on_press(self, event):
        self.last_xy = (event.x, event.y)
        self._paint(event.x, event.y, event.x, event.y)

    def on_drag(self, event):
        if self.last_xy is not None:
            self._paint(self.last_xy[0], self.last_xy[1], event.x, event.y)
        self.last_xy = (event.x, event.y)

    def on_release(self, event):
        self.last_xy = None

    def _paint(self, x0, y0, x1, y1):
        w = BRUSH_WIDTH
        self.draw.line([(x0, y0), (x1, y1)], fill=255, width=w)
        r = w // 2
        self.draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=255)
        # keep the Tk canvas and the PIL image in sync: redraw from PIL
        self._refresh_input_photo(Image.fromarray(np.asarray(self.canvas_img)))
        # draw the new segment on the Tk canvas too
        self.canvas_widget.create_line(x0, y0, x1, y1, fill="white", width=w, capstyle="round")
        self.canvas_widget.create_oval(x1 - r, y1 - r, x1 + r, y1 + r, fill="white", outline="white")
        self.raw_pil = Image.fromarray(np.asarray(self.canvas_img)).resize((CANVAS_SIZE, CANVAS_SIZE))

    def _refresh_input_photo(self, pil_img):
        disp = pil_img.resize((PREVIEW_SIZE, PREVIEW_SIZE), Image.NEAREST).convert("RGB")
        self.photo_input = ImageTk.PhotoImage(disp)
        self.input_label.configure(image=self.photo_input)

    def clear_canvas(self):
        self.canvas_widget.delete("all")
        self.canvas_img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.canvas_img)
        self.raw_pil = None
        self.input_label.configure(image="")
        self.proc_label.configure(image="")
        for p in (self.cnn_panel, self.svm_panel):
            p["pred"].configure(text="—")
            p["conf"].configure(text="confidence —")
            p["bars"].delete("all")
        self.status.configure(text="Cleared. Draw a character or load an image.")

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Select a handwritten character image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
        except Exception as exc:  # pragma: no cover
            messagebox.showerror("Load error", f"Cannot open image:\n{exc}")
            return
        self.raw_pil = img
        self.canvas_widget.delete("all")
        # show in canvas area (scaled, keeping aspect)
        thumb = img.copy()
        thumb.thumbnail((CANVAS_SIZE, CANVAS_SIZE))
        self.raw_thumb = ImageTk.PhotoImage(thumb)
        self.canvas_widget.create_image(CANVAS_SIZE // 2, CANVAS_SIZE // 2, image=self.raw_thumb)
        self._refresh_input_photo(thumb)
        self.status.configure(text=f"Loaded: {os.path.basename(path)}  ({img.width}×{img.height}). Press Recognize.")

    # ---------------------------------------------------------- recognize
    def recognize(self):
        if self.raw_pil is None:
            messagebox.showinfo("No input", "Draw a character or load an image first.")
            return
        try:
            arr28, proc_preview = preprocess_external_image(self.raw_pil)
        except Exception as exc:  # pragma: no cover
            messagebox.showerror("Preprocessing error", str(exc))
            return
        if arr28.max() == 0:
            messagebox.showinfo("Empty input", "The image appears to be empty.")
            return

        self.photo_proc = ImageTk.PhotoImage(proc_preview.convert("RGB"))
        self.proc_label.configure(image=self.photo_proc)

        t0 = time.time()
        res = self.rec.predict(arr28)
        elapsed_ms = (time.time() - t0) * 1000
        self.result = res
        mapping = self.rec.mapping

        self._update_panel(self.cnn_panel, res["cnn_top1"], res["cnn_conf"],
                           [(res["cnn_top5"][i], float(res["cnn_probs"][res["cnn_top5"][i]])) for i in range(5)], mapping)
        # SVM confidence: softmax over decision values (for display only)
        svm_top = res["svm_top5"]
        self._update_panel(self.svm_panel, res["svm_top1"], float(res["svm_probs"][res["svm_top1"]]),
                           [(svm_top[i], float(res["svm_probs"][svm_top[i]])) for i in range(5)], mapping)

        agree = "agree" if res["cnn_top1"] == res["svm_top1"] else "disagree"
        self.status.configure(
            text=f"CNN: '{mapping[res['cnn_top1']]}' ({res['cnn_conf']*100:.1f}%)   |   "
                 f"SVM: '{mapping[res['svm_top1']]}' ({res['svm_probs'][res['svm_top1']]*100:.1f}%)   |   "
                 f"models {agree}   |   inference {elapsed_ms:.1f} ms")

    def _update_panel(self, panel, top1, conf, top5, mapping):
        panel["pred"].configure(text=mapping[top1])
        panel["conf"].configure(text=f"confidence {conf*100:.1f}%")
        c = panel["bars"]
        c.delete("all")
        maxv = max(p for _, p in top5) if top5 else 1.0
        for i, (cls, prob) in enumerate(top5):
            y = 6 + i * 25
            c.create_text(22, y + 9, text=mapping[cls], anchor="e", fill=FG, font=("DejaVu Sans", 10, "bold"))
            w = int(230 * (prob / maxv)) if maxv > 0 else 0
            c.create_rectangle(30, y, 30 + 230, y + 18, fill="#3b3d4a", outline="")
            c.create_rectangle(30, y, 30 + w, y + 18, fill=panel["accent"], outline="")
            c.create_text(268, y + 9, text=f"{prob*100:5.1f}%", anchor="w", fill=FG, font=("DejaVu Sans", 9))


def main():
    root = tk.Tk()
    RecognitionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
