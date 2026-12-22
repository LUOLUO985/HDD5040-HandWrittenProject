"""Capture GUI screenshots for the report (runs the real Tkinter GUI on the
X display and drives it with synthetic mouse events / image loading)."""
import os
import sys
import time

import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)


def snap(path):
    os.system(f"scrot -o {path}")


def main():
    root = tk.Tk()
    app = gui.RecognitionGUI(root)
    root.update()
    time.sleep(0.3)

    # ---- 1) Draw a digit "7" with synthetic mouse events on the canvas ----
    app.clear_canvas()
    cw = app.canvas_widget
    strokes = [
        [(70, 70), (210, 70)],                      # top bar
        [(210, 70), (120, 225)],                    # diagonal
    ]
    for stroke in strokes:
        x0, y0 = stroke[0]
        cw.event_generate("<ButtonPress-1>", x=x0, y=y0)
        prev = stroke[0]
        for nxt in stroke[1:]:
            steps = max(2, int(max(abs(nxt[0] - prev[0]), abs(nxt[1] - prev[1])) / 4))
            for s in range(1, steps + 1):
                x = int(prev[0] + (nxt[0] - prev[0]) * s / steps)
                y = int(prev[1] + (nxt[1] - prev[1]) * s / steps)
                cw.event_generate("<B1-Motion>", x=x, y=y)
                root.update()
            prev = nxt
        cw.event_generate("<ButtonRelease-1>", x=prev[0], y=prev[1])
        root.update()
    app.recognize()
    root.update()
    time.sleep(0.4)
    snap(os.path.join(OUT, "gui_screenshot_draw.png"))

    # ---- 2) Load an image file (white ink on black) ----
    from PIL import Image, ImageTk
    path = os.path.join(ROOT, "demo_images", "sample_A.png")
    app.raw_pil = Image.open(path).convert("RGB")
    app.canvas_widget.delete("all")
    thumb = app.raw_pil.copy()
    thumb.thumbnail((gui.CANVAS_SIZE, gui.CANVAS_SIZE))
    app.raw_thumb = ImageTk.PhotoImage(thumb)
    app.canvas_widget.create_image(gui.CANVAS_SIZE // 2, gui.CANVAS_SIZE // 2, image=app.raw_thumb)
    app._refresh_input_photo(thumb)
    app.status.configure(text=f"Loaded: sample_A.png  (280×280). Press Recognize.")
    app.recognize()
    root.update()
    time.sleep(0.4)
    snap(os.path.join(OUT, "gui_screenshot_load.png"))

    # ---- 3) Load a light-background (paper-style) image to show auto-inversion ----
    path = os.path.join(ROOT, "demo_images", "sample_A_inverted.png")
    app.raw_pil = Image.open(path).convert("RGB")
    app.canvas_widget.delete("all")
    thumb = app.raw_pil.copy()
    thumb.thumbnail((gui.CANVAS_SIZE, gui.CANVAS_SIZE))
    app.raw_thumb = ImageTk.PhotoImage(thumb)
    app.canvas_widget.create_image(gui.CANVAS_SIZE // 2, gui.CANVAS_SIZE // 2, image=app.raw_thumb)
    app._refresh_input_photo(thumb)
    app.status.configure(text=f"Loaded: sample_A_inverted.png  (280×280). Press Recognize.")
    app.recognize()
    root.update()
    time.sleep(0.4)
    snap(os.path.join(OUT, "gui_screenshot_paper.png"))

    print("draw status:", app.status.cget("text"))
    root.destroy()


if __name__ == "__main__":
    main()
