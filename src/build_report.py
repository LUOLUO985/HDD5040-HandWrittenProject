"""Build the final Word report (Handwritten_Character_Recognition_Report.docx)
with python-docx: custom styles, numbered headings, figures, tables, captions.
"""
import json
import os

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
ART = os.path.join(ROOT, "artifacts")
OUT = os.path.join(ROOT, "Handwritten_Character_Recognition_Report.docx")

with open(os.path.join(ART, "test_results.json")) as f:
    RES = json.load(f)
with open(os.path.join(ART, "cnn_meta.json")) as f:
    CNN_META = json.load(f)
with open(os.path.join(ART, "svm_meta.json")) as f:
    SVM_META = json.load(f)
with open(os.path.join(ART, "comparison_summary.json")) as f:
    SUM = json.load(f)
with open(os.path.join(ROOT, "data", "processed", "preprocessing_stats.json")) as f:
    STATS = json.load(f)

SV, CN = RES["svm"], RES["cnn"]


# ----------------------------------------------------------------- helpers
def set_cell_bg(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
               "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
               "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription"]


def _insert_tblpr_child(tblPr, el):
    """Insert a tblPr child at its schema-ordered position."""
    tag = el.tag.split("}")[1]
    idx = TBLPR_ORDER.index(tag)
    for child in list(tblPr):
        ctag = child.tag.split("}")[1]
        if ctag in TBLPR_ORDER and TBLPR_ORDER.index(ctag) > idx:
            child.addprevious(el)
            return
    tblPr.append(el)


def set_cell_borders(table, color="7f8c9a", sz="4"):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    _insert_tblpr_child(tblPr, borders)


def add_caption(doc, text, before=False, keep_with_next=False):
    p = doc.add_paragraph(style="Caption")
    run = p.add_run(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if keep_with_next:
        p.paragraph_format.keep_with_next = True
    return p


def add_figure(doc, filename, width_in, caption, label=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(os.path.join(FIG, filename), width=Inches(width_in))
    add_caption(doc, caption)


def add_table(doc, header, rows, caption=None, col_widths=None, font_size=9,
              header_bg="2F5597", first_col_bold=False, zebra=True):
    if caption:
        add_caption(doc, caption, keep_with_next=True)
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_cell_borders(t)
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h))
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(hdr[i], header_bg)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            if first_col_bold and ci == 0:
                r.bold = True
            if zebra and ri % 2 == 1:
                set_cell_bg(cells[ci], "EAF0F8")
    if col_widths:
        t.autofit = False
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            if i < len(col_widths):
                gc.set(qn("w:w"), str(int(col_widths[i] * 1440)))
        for row in t.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    # keep rows from splitting across pages and keep the table together
    for row in t.rows:
        trPr = row._tr.get_or_add_trPr()
        cantSplit = OxmlElement("w:cantSplit")
        trPr.append(cantSplit)
        for cell in row.cells:
            for pp in cell.paragraphs:
                pp.paragraph_format.keep_with_next = True
    # last row: allow break after
    for cell in t.rows[-1].cells:
        for pp in cell.paragraphs:
            pp.paragraph_format.keep_with_next = False
    doc.add_paragraph()
    return t


def para(doc, text, style=None, bold_lead=None, align=None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    p.add_run(text)
    if align:
        p.alignment = align
    return p


def bullets(doc, items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        if isinstance(it, tuple):
            r = p.add_run(it[0])
            r.bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Handwritten Character Recognition — EMNIST Balanced  |  Page ")
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    p._p.append(fld)


def shade_paragraph(p, hex_color):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    pPr.append(shd)


# ----------------------------------------------------------------- document
doc = Document()

# Page setup A4
for section in doc.sections:
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    add_page_number_footer(section)

# Base styles
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(5)
st.paragraph_format.line_spacing = 1.15

for lvl, size, color in [(1, 16, RGBColor(0x1F, 0x38, 0x64)),
                         (2, 13, RGBColor(0x2F, 0x55, 0x97)),
                         (3, 11.5, RGBColor(0x2F, 0x55, 0x97))]:
    hs = doc.styles[f"Heading {lvl}"]
    hs.font.name = "Calibri"
    hs.font.size = Pt(size)
    hs.font.bold = True
    hs.font.color.rgb = color
    hs.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
    hs.paragraph_format.space_after = Pt(4)
    hs.paragraph_format.keep_with_next = True

cap = doc.styles["Caption"]
cap.font.name = "Calibri"
cap.font.size = Pt(9)
cap.font.italic = True
cap.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
cap.font.bold = False
cap.paragraph_format.space_after = Pt(8)

# ---------------- Title page ----------------
for _ in range(5):
    doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Handwritten Character Recognition on EMNIST Balanced")
r.font.size = Pt(26); r.font.bold = True
r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("A Custom Convolutional Neural Network vs. a HOG + RBF-SVM Classifier")
r.font.size = Pt(15); r.font.color.rgb = RGBColor(0x2F, 0x55, 0x97)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Project Report — Pattern Recognition / Machine Learning")
r.font.size = Pt(11.5); r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
for _ in range(2):
    doc.add_paragraph()
# central banner figure
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(os.path.join(FIG, "fig_dataset_samples.png"), width=Inches(6.2))
for _ in range(3):
    doc.add_paragraph()
info = doc.add_table(rows=4, cols=2)
info.alignment = WD_TABLE_ALIGNMENT.CENTER
labels = [("Task", "47-class handwritten character recognition (digits 0–9, letters A–Z, a b d e f g h n q r t)"),
          ("Dataset", "EMNIST Balanced (official split; 112,800 train / 18,800 test images, 28×28 grayscale)"),
          ("Models", "Model 1: Custom CNN (PyTorch, defined from scratch)   ·   Model 2: HOG + RBF-SVM (scikit-learn)"),
          ("Date", "19 December 2026")]
for i, (k, v) in enumerate(labels):
    c0, c1 = info.rows[i].cells
    c0.width = Inches(1.1); c1.width = Inches(5.4)
    c0.text = ""; r = c0.paragraphs[0].add_run(k); r.bold = True; r.font.size = Pt(10); r.font.color.rgb = RGBColor(0x2F, 0x55, 0x97)
    c1.text = ""; r = c1.paragraphs[0].add_run(v); r.font.size = Pt(10)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("\nPrepared with the ClawsGO Science Harness (ClawsGO Science Agent)")
r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
doc.add_page_break()

# ---------------- Table of contents (static, with page numbers added later if needed) ----------------
# We use a manual contents list without page numbers to stay layout-independent.
p = doc.add_paragraph()
r = p.add_run("Contents"); r.font.size = Pt(16); r.font.bold = True; r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
toc_items = [
    "1  Introduction", "2  Dataset and Preprocessing", "3  Methodology",
    "4  System Implementation", "5  Experimental Setup", "6  Results and Analysis",
    "7  Discussion", "8  Conclusion", "9  Declaration of AI Usage",
    "Appendix A  Repository Structure and How to Reproduce",
]
for it in toc_items:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(it); r.font.size = Pt(10.5)
doc.add_page_break()

# =====================================================================
# 1 Introduction
# =====================================================================
doc.add_heading("1  Introduction", level=1)
para(doc, "Handwritten character recognition (HCR) is the task of mapping an image of a handwritten "
          "symbol to its textual identity. It is a classical benchmark problem in pattern recognition and a "
          "building block of document digitisation pipelines: postal code sorting, bank cheque reading, form "
          "processing, automatic grading, and historical archive transcription all rely on a reliable "
          "character classifier. Although modern deep networks reach very high accuracy on isolated digits, "
          "recognising a mixture of digits and letters written by many different writers remains "
          "non-trivial because of large within-class variability, wide between-class similarity (for "
          "example O vs 0, 1 vs I vs L, F vs f), and class imbalance across natural writing samples.")
para(doc, "This project implements and compares two complete recognition systems that solve exactly the "
          "same 47-class classification problem on the same data:")
bullets(doc, [
    ("Model 1 — Custom CNN (deep learning). ", "A convolutional neural network whose architecture is designed "
     "from scratch in PyTorch using only basic layers (Conv2d, BatchNorm, ReLU, MaxPool, Dropout, Linear). "
     "No pre-built or pretrained network from a model zoo is used."),
    ("Model 2 — HOG + RBF-SVM (traditional machine learning). ", "A hand-crafted HOG descriptor (324 features) "
     "standardised with training-set statistics and classified by a support vector machine with an RBF kernel."),
])
para(doc, "Both models use the same single stratified train/validation/test split, the same evaluation "
          "metrics, and the same untouched official test set. In addition, a desktop graphical user "
          "interface (Tkinter) lets a user draw a character or load an image and see the prediction of "
          "both models side by side.")
doc.add_heading("1.1  Objectives", level=2)
bullets(doc, [
    "Prepare the EMNIST Balanced dataset with a reproducible, stratified single split and train-only preprocessing.",
    "Design and implement a custom CNN architecture from scratch and train it with the PyTorch framework.",
    "Implement a traditional HOG + RBF-SVM baseline and tune its hyper-parameters on the validation set.",
    "Compare both models on the official test set with accuracy, macro precision/recall/F1, per-class metrics, confusion matrices, top-k accuracy, timing and model size.",
    "Deliver an interactive GUI and a reproducible code repository.",
])
doc.add_heading("1.2  Application scenarios", level=2)
para(doc, "The 47-class Balanced task (digits plus the 37 letter classes that remain after merging visually "
          "identical upper/lowercase letters) mirrors realistic form and document recognition, where a field "
          "may contain a digit or a letter: postal codes, alphanumeric form fields, licence plates, "
          "handwritten exam identifiers, and archive indexing.")

# =====================================================================
# 2 Dataset and Preprocessing
# =====================================================================
doc.add_heading("2  Dataset and Preprocessing", level=1)
doc.add_heading("2.1  Source and characteristics", level=2)
para(doc, "EMNIST (Extended MNIST) was released by Cohen et al. (2017) and extends the NIST Special Database 19 "
          "of handwritten characters by converting it to a 28×28 pixel, centred format compatible with MNIST. "
          "The Balanced split contains 47 classes: the ten digits 0–9, the 26 uppercase letters A–Z, and the 11 "
          "lowercase letter classes that are visually distinct from their uppercase counterparts (a, b, d, e, f, "
          "g, h, n, q, r, t). Classes such as C/c, O/o, W/w and X/x are merged because they are practically "
          "indistinguishable in the source data. The data were downloaded from the official NIST mirror as "
          "gzip.zip (561.8 MB) and read from the IDX files.")
add_table(doc,
          ["Property", "Value"],
          [["Full official size", "112,800 training + 18,800 test images"],
           ["Image format", "28×28 pixels, 8-bit grayscale (0 = background, 255 = ink)"],
           ["Classes", "47 (10 digits, 26 uppercase letters, 11 lowercase letters)"],
           ["Samples per class", "2,400 (training) and 400 (test) — exactly balanced"],
           ["Annotations", "Integer label 0–46; mapping file emnist-balanced-mapping.txt maps label → ASCII code"],
           ["Store size", "data/processed/emnist_balanced_split.npz (32 MB compressed)"]],
          caption="Table 1. EMNIST Balanced dataset characteristics.", col_widths=[1.7, 4.8])
doc.add_heading("2.2  Orientation fix and data format", level=2)
para(doc, "The official EMNIST IDX images are stored transposed relative to their true orientation: each 28×28 "
          "array is the transpose of the upright glyph. Applying np.swapaxes(axes=(1,2)) restores upright "
          "digits and letters; this was verified visually on asymmetric classes (2, 3, F, G, J, L, P, R). "
          "Without this step the images appear rotated by 90° and mirrored, which would still be learnable "
          "but is not the intended character orientation and would make the GUI unusable.")
para(doc, "Figure 1 shows one training example of every class in the corrected orientation together with "
          "the training class counts (exactly 2,400 per class).")
add_figure(doc, "fig_dataset_samples.png", 6.4,
           "Figure 1. EMNIST Balanced: one training image per class in the corrected upright orientation "
           "(left) and training-set class balance (right).")

doc.add_heading("2.3  Dataset splitting", level=2)
para(doc, "The official EMNIST partitions are 112,800 training images and 18,800 test images. To obtain "
          "an independent validation set, the official training partition was split ONCE with "
          "train_test_split(stratify=y, random_state=42) into 92,894 training images (70 % of the full data) "
          "and 19,906 validation images (15 %). The official test set of 18,800 images (400 per class, 15 %) "
          "was kept completely untouched until the single final evaluation. The split indices and all "
          "subsets are stored in one file, emnist_balanced_split.npz, which both models load; neither model "
          "performs its own split.")
add_table(doc,
          ["Subset", "Images", "Share", "Per-class min–max", "Source"],
          [["Training", "92,894", "70.0 %", "1,976 – 1,977", "Official training partition, split seed 42"],
           ["Validation", "19,906", "15.0 %", "423 – 424", "Official training partition, split seed 42"],
           ["Test", "18,800", "15.0 %", "400 – 400", "Official EMNIST test partition, untouched"],
           ["Total", "131,600", "100 %", "2,800 – 2,801", "—"]],
          caption="Table 2. Single stratified split used identically by both models and the GUI.",
          col_widths=[0.95, 0.85, 0.75, 1.2, 2.45])

doc.add_heading("2.4  Preprocessing", level=2)
para(doc, "Preprocessing is deliberately kept simple and identical for both models. The only learned "
          "preprocessing parameters are the global pixel mean and standard deviation of the training subset, "
          "fitted on the training subset only and written to preprocessing_stats.json:")
bullets(doc, [
    "Grayscale input: images are already single-channel 8-bit; pixel values are scaled to [0, 1] by dividing by 255.",
    "Normalisation: the training-set mean μ = 0.17507 and standard deviation σ = 0.33319 (on the [0,1] scale) "
    "are applied as x' = (x − μ)/σ to training, validation and test data alike. The same constants are used by the GUI.",
    "No noise removal, deskewing or centring is applied: EMNIST images are already size-normalised and centred "
    "by construction from NIST SD19.",
    "Feature extraction (SVM branch only): HOG with 9 orientation bins, 7×7-pixel cells (4×4 grid), "
    "2×2-cell blocks with 50 % overlap and L2-Hys block normalisation → 3×3×2×2×9 = 324 features per image, "
    "then standardised with a StandardScaler fitted on the training subset only.",
    "Augmentation (CNN branch only): applied online to training batches only — random affine transform "
    "(rotation ±10°, translation ±2 px, scale 0.9–1.1) and random erasing (cutout, p = 0.25, 2–15 % of the area). "
    "Validation and test images are never augmented (Figure 2).",
])
add_figure(doc, "fig_augmentation.png", 5.9,
           "Figure 2. Online augmentation applied only to the CNN training set: random affine warping and "
           "random erasing. Validation and test images are passed through unchanged.")
para(doc, "Figure 3 shows the pixel intensity distribution of the training set. About 80 % of pixels are "
          "exactly zero (background), which is why a per-pixel mean/std normalisation is important for the CNN "
          "but also why the classifiers must rely on shape rather than raw intensity statistics.")
add_figure(doc, "fig_pixel_hist.png", 4.6,
           "Figure 3. Pixel intensity distribution of the training subset (log scale).")

doc.add_heading("2.5  Challenges and limitations", level=2)
bullets(doc, [
    "Intrinsic ambiguity: identical or nearly identical glyphs belong to different classes (O vs 0, 1 vs I vs L, "
    "F vs f, q vs 9, g vs 9, 2 vs Z). These pairs dominate the residual error of any single-character model.",
    "Writer diversity: NIST SD19 contains many writers with very different stroke styles, slants and thicknesses; "
    "a single writer's style is seen only once.",
    "Low resolution: 28×28 grayscale loses fine stroke information (e.g. whether an oval has a descender).",
    "Closed-set task: the model must always output one of the 47 classes; there is no rejection option for "
    "non-character input.",
    "EMNIST Balanced merges similar uppercase/lowercase letters, so it does not distinguish 'C' from 'c'.",
    "Split constraint: the official test set is fixed and small per class (400), so per-class differences of "
    "about ±2 % are within sampling noise.",
])

# =====================================================================
# 3 Methodology
# =====================================================================
doc.add_heading("3  Methodology", level=1)
doc.add_heading("3.1  Problem formulation", level=2)
para(doc, "Both models solve the same supervised multi-class classification problem: given an image "
          "x ∈ R^(28×28), predict a label y ∈ {0, …, 46}. Both output a class prediction and a vector of "
          "47 class scores; for display in the GUI these scores are converted to probabilities (softmax for the "
          "CNN logits; softmax over the 47 one-vs-one-aggregated SVM decision values, which is a display "
          "convenience and not a calibrated probability).")

doc.add_heading("3.2  Model 1 — HOG + RBF-SVM (traditional machine learning)", level=2)
para(doc, "Histogram of Oriented Gradients (HOG) summarises local edge directions. The gradient of each pixel is "
          "computed; within every 7×7-pixel cell the orientations (9 bins over 180°, unsigned) are accumulated "
          "with bilinear votes weighted by gradient magnitude. Neighbouring 2×2 cells are concatenated into a "
          "block and normalised (L2-Hys, i.e. L2 then clipping to 0.2 and re-normalising), which makes the "
          "descriptor robust to contrast and illumination differences. A 28×28 image gives a 4×4 grid of cells "
          "and a 3×3 grid of overlapping blocks, i.e. 3×3×2×2×9 = 324 features. HOG captures the local stroke "
          "orientation pattern while discarding exact pixel positions, giving a compact shape descriptor.")
para(doc, "The support vector machine finds the maximum-margin separating hyperplane in a kernel-induced "
          "feature space. With the RBF kernel K(x, x') = exp(−γ‖x − x'‖²) the decision function is a weighted "
          "sum over support vectors, f(x) = Σ α_i y_i K(x_i, x) + b. SVM training is a convex quadratic "
          "programme (solved by LIBSVM/SVC). For 47 classes scikit-learn uses the one-vs-one scheme (47·46/2 = "
          "1,081 binary classifiers), aggregated by decision_function_shape='ovr' for prediction.")
para(doc, "Why HOG + RBF-SVM was chosen as the traditional model: it is one of the strongest classical image "
          "classifiers, is deterministic and convex (no local minima), and provides a fair non-deep baseline. "
          "Its two hyper-parameters are the regularisation strength C (trade-off between margin width and "
          "training errors) and the kernel width γ (reach of each support vector).")
para(doc, "Hyper-parameter selection was performed on the validation set only, using a stratified 12,000-image "
          "subset of the training set for fitting (to keep the search affordable on 2 CPU cores) and a "
          "stratified 5,000-image validation subset for scoring. The best configuration was then refit on the "
          "full 92,894-image training subset. No test image was used for tuning.")

doc.add_heading("3.3  Model 2 — Custom CNN (deep learning)", level=2)
para(doc, "The convolutional neural network was designed from scratch for this task and implemented in "
          "PyTorch. It uses only the permitted basic components: nn.Conv2d, nn.BatchNorm2d/1d, ReLU, "
          "nn.MaxPool2d, nn.Dropout and nn.Linear, with a hand-written forward pass. The architecture is "
          "shown in Figure 4 and summarised in Table 3.")
add_figure(doc, "fig_cnn_architecture.png", 6.5,
           "Figure 4. Custom CNN architecture (HandwrittenCNN). Each block contains two 3×3 convolutions with "
           "batch normalisation and ReLU followed by 2×2 max-pooling; the classifier head compresses the "
           "96×3×3 feature map to 47 logits.")
add_table(doc,
          ["Stage", "Operation", "Output shape", "Parameters"],
          [["Input", "Grayscale image, normalised with train μ/σ", "1 × 28 × 28", "0"],
           ["Block 1", "Conv3×3 (1→24) + BN + ReLU; Conv3×3 (24→24) + BN + ReLU; MaxPool 2×2", "24 × 14 × 14", "5,496"],
           ["Block 2", "Conv3×3 (24→48) + BN + ReLU; Conv3×3 (48→48) + BN + ReLU; MaxPool 2×2", "48 × 7 × 7", "31,296"],
           ["Block 3", "Conv3×3 (48→96) + BN + ReLU; Conv3×3 (96→96) + BN + ReLU; MaxPool 2×2", "96 × 3 × 3", "124,800"],
           ["Flatten", "Reshape", "864", "0"],
           ["Head", "Dropout 0.4 → Linear (864→256) → BN1d → ReLU → Dropout 0.4 → Linear (256→47)", "47 logits", "234,031"],
           ["Total", "8 convolutional layers, 3 pooling layers, 2 fully connected layers", "—", "395,623"]],
          caption="Table 3. Layer-by-layer specification of the custom CNN.", col_widths=[0.75, 3.5, 1.05, 0.9],
          font_size=8.3)
para(doc, "Design rationale. Each ConvBlock uses two 3×3 convolutions: two stacked 3×3 kernels have the same "
          "5×5 receptive field as a single 5×5 kernel but fewer parameters and an extra non-linearity. Batch "
          "normalisation stabilises the distribution of activations and allows a larger learning rate; max-pooling "
          "halves the spatial resolution and gives small translation invariance; the channel width doubles "
          "24→48→96 so that increasing abstraction is matched by increasing representational capacity while the "
          "spatial size shrinks 28→14→7→3. The head uses dropout (p = 0.4) and BatchNorm1d to reduce "
          "over-fitting on the 864-dimensional feature vector. Parameter counts in Table 3 include batch-norm "
          "scale/shift parameters.")
para(doc, "Training objective and optimiser. The loss is cross-entropy with label smoothing ε = 0.05, "
          "which discourages over-confident logits on ambiguous pairs. The optimiser is AdamW (decoupled weight "
          "decay 1×10⁻⁴, initial learning rate 1×10⁻³, batch size 256) with a cosine annealing schedule over "
          "16 epochs. The checkpoint with the best validation accuracy is kept (selected on the validation "
          "set only). Gradients are computed by automatic differentiation (loss.backward()) and back-propagation "
          "through the hand-written forward pass; no pre-built or pretrained architecture is used.")
para(doc, "Why a CNN: convolutional layers share weights across spatial positions and learn hierarchical "
          "stroke filters directly from data. For handwritten characters this inductive bias (locality and "
          "translation tolerance) is very effective, and the network can learn discriminative features for "
          "confusing pairs without human feature engineering, at the cost of a longer training time.")

# =====================================================================
# 4 System Implementation
# =====================================================================
doc.add_heading("4  System Implementation", level=1)
doc.add_heading("4.1  Software environment", level=2)
bullets(doc, [
    "Hardware: ClawsGO cloud host, 2 CPU cores, 4 GB RAM, no GPU (training and inference on CPU).",
    "Software: Python 3.12, PyTorch 2.13 (CPU), torchvision 0.28 (data utilities only — no pretrained models), "
    "scikit-learn 1.9, scikit-image 0.26 (HOG), NumPy, pandas, Matplotlib, Pillow, Tkinter.",
    "Random seeds: split seed 42; CNN weight initialisation and batch order seed 42.",
])
doc.add_heading("4.2  System workflow", level=2)
add_figure(doc, "fig_workflow.png", 6.5,
           "Figure 5. End-to-end project workflow: a single split file is shared by the SVM branch, the CNN "
           "branch and the GUI.")
para(doc, "The code is organised as a small reproducible pipeline in the src/ folder:")
add_table(doc,
          ["Script", "Purpose"],
          [["src/prepare_data.py", "Read EMNIST IDX files, fix orientation, create the single stratified split, save .npz and train-only statistics"],
           ["src/train_classical.py", "HOG feature extraction, validation tuning of (C, γ), final RBF-SVM fit, saves svm_model.joblib"],
           ["src/train_cnn.py", "Defines HandwrittenCNN, training loop with online augmentation, validation checkpointing, saves cnn_best.pt and history"],
           ["src/evaluate.py", "Loads both saved models, predicts the untouched test set once, computes all metrics, confusion matrices and error indices"],
           ["src/make_figures.py", "Draws learning curves, confusion matrices, comparison bars, error galleries and CSV/markdown tables"],
           ["src/make_diagrams.py", "Draws the architecture, workflow and augmentation diagrams"],
           ["src/recognizer.py", "Shared inference wrapper for the GUI (external image → 28×28 → both models)"],
           ["src/gui.py", "Tkinter desktop application (draw or load image, show preprocessing and predictions)"],
           ["src/capture_gui_screenshots.py", "Drives the real GUI on the X display and saves screenshots for this report"]],
          caption="Table 4. Source files and their responsibilities.", col_widths=[1.75, 4.75], font_size=8.5)

doc.add_heading("4.3  Graphical user interface", level=2)
para(doc, "The GUI is a Tkinter desktop application (src/gui.py) with three panels:")
bullets(doc, [
    "1 · Input: a black 280×280 drawing canvas (mouse drawing with a round 18-pixel white brush) with Clear, "
    "Recognize and Load Image… buttons (PNG, JPG, BMP, GIF, TIFF).",
    "2 · Preprocessing: shows the input image and the 28×28 normalised image that both models receive. For "
    "external images the pipeline is: grayscale → auto-invert if the background is light → contrast "
    "normalisation → threshold haze → crop to the ink bounding box → resize to fit 20×20 → centre on a 28×28 "
    "canvas → shift to the centre of mass (the MNIST/EMNIST convention). Drawn strokes are resampled with the "
    "same bounding-box/centring procedure.",
    "3 · Prediction results: two cards, one per model, showing the predicted class in large type, a "
    "confidence value and horizontal bars with the top-5 classes and percentages. A status bar reports the "
    "two predictions, whether the models agree, and the measured inference time.",
])
para(doc, "The GUI loads both saved models at start-up (about 2 seconds) and performs inference in about "
          "30–70 ms per request, which is dominated by the one-vs-one SVM decision function. Figures 6–8 are "
          "real screenshots captured from the running application.")
add_figure(doc, "gui_screenshot_draw.png", 6.5,
           "Figure 6. GUI — a digit “7” drawn with synthetic mouse events on the canvas. Both models list "
           "top-5 classes; the CNN predicts 7 with 67.9 % confidence, while the SVM's highest-scoring class is "
           "“t” (64.9 %) followed by 7 (23.8 %) — the thick horizontal bar makes the 7 look like a crossed t.")
add_figure(doc, "gui_screenshot_load.png", 6.5,
           "Figure 7. GUI — an external PNG image (an EMNIST test letter “A”, upscaled to 280×280) loaded with "
           "Load Image…. After cropping and centring, both models predict “A” (CNN 96.6 %, SVM 65.5 %).")
add_figure(doc, "gui_screenshot_paper.png", 6.5,
           "Figure 8. GUI — the same letter with inverted colours (dark ink on a light “paper” background). "
           "The auto-inversion step produces the same 28×28 input and identical predictions, illustrating that "
           "the system is not restricted to white-on-black images.")

# =====================================================================
# 5 Experimental Setup
# =====================================================================
doc.add_heading("5  Experimental Setup", level=1)
doc.add_heading("5.1  Data splitting and fairness rules", level=2)
para(doc, "All comparisons use the single split in Table 2. The validation set was used to tune the SVM "
          "hyper-parameters and to select the CNN checkpoint (best validation accuracy). Neither model was "
          "fitted on validation data, and the test set was loaded exactly once by evaluate.py after both "
          "models were final. Preprocessing statistics and the feature scaler were fitted on the training "
          "subset only; augmentation was applied to training batches only.")
doc.add_heading("5.2  Training configuration", level=2)
add_table(doc,
          ["Setting", "HOG + RBF-SVM", "Custom CNN"],
          [["Input representation", "HOG 324-dim, standardised", "28×28 normalised image (μ/σ of train)"],
           ["Training samples", "92,894 (full training subset)", "92,894 (full training subset)"],
           ["Validation samples", "19,906 (tuning: 5,000 stratified for search)", "19,906 (checkpoint selection)"],
           ["Hyper-parameters", "C = 10, γ = 'scale' (1/(n·Var)); RBF kernel; one-vs-one; cache 900 MB",
            "channels 24-48-96, FC 256, dropout 0.4, AdamW lr 1e-3, weight decay 1e-4, batch 256, label smoothing 0.05"],
           ["Schedule / stopping", "Single convex fit (LIBSVM)", "16 epochs, cosine annealing, best-val checkpoint"],
           ["Augmentation (train only)", "None (HOG is not aug. during SVM fit)", "Affine (±10°, ±2 px, scale 0.9–1.1) + random erasing p=0.25"],
           ["Training time (CPU, 2 cores)", f"{SV['train_time_s']:.1f} s (+ {SVM_META['hog_train_s']:.1f} s HOG extraction)",
            f"{CN['train_time_s']:.1f} s ({CN['avg_epoch_time_s']:.1f} s/epoch, 16 epochs)"],
           ["Model size", f"{SV['model_file_size_mb']:.1f} MB (56,041 support vectors)", f"{CN['model_file_size_mb']:.2f} MB (395,623 parameters)"]],
          caption="Table 5. Training configuration of the two models.", col_widths=[1.25, 2.25, 3.0], font_size=8.3)
doc.add_heading("5.3  Hyper-parameter tuning", level=2)
para(doc, "SVM tuning: an exploratory validation search over C ∈ {1, 10, 50} and γ ∈ {'scale', 0.001, 0.01, "
          "0.03, 0.05} was evaluated on a stratified 12,000-image training subset and 5,000-image validation "
          "subset (Table 6 shows representative entries). All C values gave nearly identical validation "
          "accuracy at γ = 'scale' (~82.6 % on the 5,000-image subset), showing that the SVM is insensitive "
          "to C once features are standardised; γ had a strong effect (γ = 0.01 was 4 pp worse, γ = 0.03 "
          "collapsed because squared distances are ~640 after standardisation). The final model uses "
          "C = 10, γ = 'scale'.")
add_table(doc,
          ["C", "γ", "Validation accuracy (5k subset)", "Macro-F1", "Fit time (s)"],
          [["1", "scale", "82.48 %", "82.31 %", "8.6"],
           ["10", "scale", "82.56 %", "82.49 %", "8.2"],
           ["50", "scale", "82.42 %", "82.36 %", "8.2"],
           ["10", "0.001", "81.08 %", "80.97 %", "4.3"],
           ["10", "0.01", "78.78 %", "78.97 %", "19.9"],
           ["10", "0.03", "53.30 %", "60.09 %", "22.3"],
           ["10", "0.05", "23.82 %", "29.69 %", "28.7"]],
          caption="Table 6. SVM validation grid (12,000 training / 5,000 validation samples). The selected "
                  "configuration is C = 10, γ = scale (third row).", col_widths=[0.6, 0.9, 2.0, 1.0, 1.0])
para(doc, "CNN configuration: the architecture and optimiser settings were fixed before the final run "
          "(Table 5). During the 16-epoch run the validation accuracy rose monotonically and reached its "
          "maximum at the final epoch (89.92 %), so the epoch-16 checkpoint was selected; no early stopping "
          "occurred. Both the training and the validation losses were still decreasing slightly at the end "
          "(0.699 and 0.300 in the last epoch), i.e. the schedule finished before the model had stopped "
          "improving, and the gap between the two losses reflects the different measurement conditions "
          "(augmented batches with dropout active during training versus clean images in inference mode).")

doc.add_heading("5.4  Evaluation metrics", level=2)
bullets(doc, [
    ("Accuracy: ", "fraction of test images whose top-1 prediction equals the true label."),
    ("Precision, recall, F1 (macro-averaged): ", "per-class precision = TP/(TP+FP), recall = TP/(TP+FN), "
     "F1 = 2PR/(P+R); the macro average weights all 47 classes equally, which is appropriate because the test "
     "set is exactly balanced. Weighted F1 is also reported and coincides with macro F1 here."),
    ("Top-3 / top-5 accuracy: ", "whether the true class is among the k highest-scoring classes; useful for "
     "ranking quality, especially on ambiguous glyph pairs."),
    ("Confusion matrix: ", "47×47 table of true vs predicted counts, analysed both as raw counts and "
     "row-normalised (recall per class)."),
    ("Efficiency: ", "training time, batch inference time per image on the test set, median single-image "
     "latency, and model file size."),
])

# =====================================================================
# 6 Results and Analysis
# =====================================================================
doc.add_heading("6  Results and Analysis", level=1)
doc.add_heading("6.1  Main results on the test set", level=2)
para(doc, "Table 7 reports the final evaluation on the untouched 18,800-image official test set. The custom "
          "CNN outperforms the HOG + RBF-SVM baseline on every metric: accuracy 89.79 % vs 85.51 % "
          "(+4.29 percentage points) and macro F1 89.68 % vs 85.46 %.")
add_table(doc,
          ["Metric", "HOG + RBF-SVM", "Custom CNN", "Difference (CNN − SVM)"],
          [["Test accuracy", f"{SV['accuracy']*100:.2f} %", f"{CN['accuracy']*100:.2f} %", f"+{(CN['accuracy']-SV['accuracy'])*100:.2f} pp"],
           ["Top-3 accuracy", f"{SV['top3_accuracy']*100:.2f} %", f"{CN['top3_accuracy']*100:.2f} %", f"+{(CN['top3_accuracy']-SV['top3_accuracy'])*100:.2f} pp"],
           ["Top-5 accuracy", f"{SV['top5_accuracy']*100:.2f} %", f"{CN['top5_accuracy']*100:.2f} %", f"+{(CN['top5_accuracy']-SV['top5_accuracy'])*100:.2f} pp"],
           ["Macro precision", f"{SV['macro_precision']*100:.2f} %", f"{CN['macro_precision']*100:.2f} %", f"+{(CN['macro_precision']-SV['macro_precision'])*100:.2f} pp"],
           ["Macro recall", f"{SV['macro_recall']*100:.2f} %", f"{CN['macro_recall']*100:.2f} %", f"+{(CN['macro_recall']-SV['macro_recall'])*100:.2f} pp"],
           ["Macro F1", f"{SV['macro_f1']*100:.2f} %", f"{CN['macro_f1']*100:.2f} %", f"+{(CN['macro_f1']-SV['macro_f1'])*100:.2f} pp"],
           ["Validation accuracy", f"{SV['val_accuracy']*100:.2f} %", f"{CN['val_accuracy']*100:.2f} %", f"+{(CN['val_accuracy']-SV['val_accuracy'])*100:.2f} pp"],
           ["Training time (s)", f"{SV['train_time_s']:.1f}", f"{CN['train_time_s']:.1f}", f"×{CN['train_time_s']/SV['train_time_s']:.1f}"],
           ["Test inference (ms / image, batched)", f"{SV['test_ms_per_image']:.2f}", f"{CN['test_ms_per_image']:.2f}", f"×{SV['test_ms_per_image']/CN['test_ms_per_image']:.0f} faster CNN"],
           ["Single-image latency (ms, median)", f"{SV['single_image_latency_ms']:.1f}", f"{CN['single_image_latency_ms']:.1f}", f"×{SV['single_image_latency_ms']/CN['single_image_latency_ms']:.0f} faster CNN"],
           ["Model file size (MB)", f"{SV['model_file_size_mb']:.1f}", f"{CN['model_file_size_mb']:.2f}", "—"],
           ["Parameters / support vectors", f"{SV['n_support_vectors']:,} SVs", f"{CN['params']:,} params", "—"]],
          caption="Table 7. Final test-set results of both models (same split, same metrics).",
          col_widths=[2.0, 1.6, 1.6, 1.5], font_size=8.5)
add_figure(doc, "fig_model_comparison.png", 6.2,
           "Figure 9. Test-set metric comparison between the HOG + RBF-SVM and the custom CNN.")
para(doc, "A paired comparison confirms that the difference is statistically decisive: on the 18,800 test "
          "images the CNN is correct and the SVM wrong on 1,339 cases, while the reverse occurs on 533 cases "
          "(McNemar test: χ² = 346.2, p ≈ 9×10⁻⁸⁰; difference 4.29 pp, 95 % CI 3.84–4.74 pp). The two models "
          "agree on 88.8 % of test images; when they agree their shared prediction is correct 93.1 % of the time, "
          "whereas when they disagree the CNN is correct on 63.6 % of the cases and the SVM on 25.3 %.")
add_figure(doc, "fig_time_complexity.png", 6.4,
           "Figure 10. Practical cost comparison: training time, batched inference time per test image, and "
           "single-image latency (median over 200 CNN and 50 SVM calls).")

doc.add_heading("6.2  CNN training curves", level=2)
para(doc, "Figure 11 shows the training and validation loss and accuracy curves for the 16 epochs. With "
          "label smoothing the training cross-entropy has a floor of about 0.70, which it approaches by "
          "epoch 16 (training accuracy 89.39 %); the validation loss decreases steadily from 0.445 to 0.300 "
          "and the validation accuracy improves from 85.79 % to 89.92 % (macro F1 89.79 %). Because validation "
          "performance never degrades, the best checkpoint is the final epoch. Both curves flatten over the "
          "last epochs while the learning rate tends to zero, so the model is close to convergence but the "
          "validation loss is still slightly decreasing. Validation accuracy exceeds training accuracy "
          "throughout, which is expected: training accuracy is measured on augmented batches during the "
          "epoch with dropout active, whereas validation uses no augmentation and inference mode.")
add_figure(doc, "fig_learning_curves.png", 6.7,
           "Figure 11. Custom CNN learning curves: (a) cross-entropy loss, (b) accuracy and validation macro-F1, "
           "(c) cosine learning-rate schedule.")
h = CNN_META["history"]
add_table(doc,
          ["Epoch", "Train loss", "Train acc", "Val loss", "Val acc", "Val macro-F1", "Time (s)"],
          [[str(e), f"{tl:.4f}", f"{ta*100:.2f} %", f"{vl:.4f}", f"{va*100:.2f} %", f"{vf*100:.2f} %", f"{tt:.1f}"]
           for e, tl, ta, vl, va, vf, tt in zip(h["epoch"], h["train_loss"], h["train_acc"], h["val_loss"],
                                               h["val_acc"], h["val_macro_f1"], h["epoch_time_s"])],
          caption="Table 8. CNN epoch-by-epoch training history (best validation accuracy at epoch 16).",
          col_widths=[0.6, 0.9, 0.95, 0.9, 0.95, 1.05, 0.75], font_size=8.3)

doc.add_heading("6.3  Confusion matrices", level=2)
para(doc, "Figures 12 and 13 show the row-normalised confusion matrices of the two models on the test set "
          "(the raw-count versions are in the figures folder: fig_cm_svm.png and fig_cm_cnn.png). Both models "
          "have a strongly diagonal matrix; the residual errors are concentrated in a small number of "
          "visually related class pairs.")
add_figure(doc, "fig_cm_svm_norm.png", 5.6,
           "Figure 12. HOG + RBF-SVM: row-normalised confusion matrix on the test set.")
add_figure(doc, "fig_cm_cnn_norm.png", 5.6,
           "Figure 13. Custom CNN: row-normalised confusion matrix on the test set.")
para(doc, "Table 9 lists the most frequent CNN confusions. The dominant pairs are O→0 (177 of 400 O images "
          "predicted as 0) and 0→O (63), F→f (162) and f→F (87), q→9 (129), L→1 (118) and 1→L (98), I→1 (86) "
          "and 1→I/1→L, g→9 (61), plus 2→Z (31) and S→5 (27). These are genuine glyph ambiguities: an oval "
          "without any stroke is simultaneously O and 0; a capital F and lowercase f differ only in the "
          "position of the crossbar relative to the baseline; the “q” class includes glyphs written like a 9 "
          "with a straight descender.")
top20 = pd.read_csv(os.path.join(ART, "cnn_top_confusions.csv"))
rows = []
for i in range(10):
    a = top20.iloc[i]
    b = top20.iloc[i + 10]
    rows.append([str(i + 1), f"{a['true']} → {a['predicted']}", str(a["count"]),
                 str(i + 11), f"{b['true']} → {b['predicted']}", str(b["count"])])
add_table(doc,
          ["Rank", "True → predicted", "Count (of 400)", "Rank", "True → predicted", "Count (of 400)"],
          rows,
          caption="Table 9. Top-20 confusions of the custom CNN on the test set (true → predicted).",
          col_widths=[0.5, 1.25, 1.05, 0.5, 1.25, 1.05], font_size=8.5)

doc.add_heading("6.4  Class-wise performance", level=2)
per = pd.DataFrame(CN["per_class"])
pers = pd.DataFrame(SV["per_class"])
merged = pd.DataFrame({"class": per["class"], "cnn_p": per["precision"], "cnn_r": per["recall"], "cnn_f1": per["f1"],
                       "svm_p": pers["precision"], "svm_r": pers["recall"], "svm_f1": pers["f1"]})
merged["diff"] = merged["cnn_f1"] - merged["svm_f1"]
worst = merged.sort_values("cnn_f1").head(10)
best = merged.sort_values("cnn_f1", ascending=False).head(5)
add_figure(doc, "fig_cnn_per_class_f1.png", 6.5,
           "Figure 14. CNN class-wise F1 on the test set (classes sorted by F1).")
para(doc, "The CNN has F1 ≥ 0.90 on 37 of the 47 classes (the SVM on 26) and F1 < 0.80 on 10 classes "
          "(the same ten for both models). The CNN improves over the SVM on 46 of 47 classes; the single "
          "exception is O (CNN 0.621 vs SVM 0.628, a difference of 3 images that is well within noise).")
rows = []
for _, r in pd.concat([worst, best]).iterrows():
    rows.append([r["class"], f"{r['cnn_p']*100:.1f}", f"{r['cnn_r']*100:.1f}", f"{r['cnn_f1']*100:.1f}",
                 f"{r['svm_f1']*100:.1f}", f"{r['diff']*100:+.1f}"])
add_table(doc, ["Class", "CNN prec.", "CNN recall", "CNN F1", "SVM F1", "ΔF1"], rows,
          caption="Table 10. Ten hardest classes and five easiest classes by CNN F1 (percent).",
          col_widths=[0.7, 1.0, 1.0, 0.9, 0.9, 0.8], font_size=8.5)
para(doc, "By category, the CNN reaches 90.18 % accuracy on digits, 90.70 % on uppercase letters and "
          "87.30 % on lowercase letters (SVM: 84.05 %, 87.20 %, 82.82 %). Lowercase letters are the hardest "
          "group for both models because several of them (a, b, d, g, q) closely resemble digits or uppercase "
          "forms, and the CNN error gallery in Figure 15 illustrates several such cases.")
add_figure(doc, "fig_error_gallery_cnn.png", 6.4,
           "Figure 15. Custom CNN: examples of misclassified test images (true → predicted).")

doc.add_heading("6.5  Comparison summary", level=2)
bullets(doc, [
    ("Accuracy and ranking quality: ", "the CNN is more accurate by 4.29 pp and its top-3/top-5 accuracy is "
     "higher (99.37 % / 99.70 % vs 98.04 % / 98.96 %), meaning the CNN's remaining errors are almost always "
     "resolved to the right class in the second or third rank."),
    ("Robustness across classes: ", "the CNN is better on 46/47 classes and improves the hard classes the most "
     "(e.g. g: +9.7 pp F1; q: +8.3 pp; 9: +7.8 pp; f: +6.8 pp; 0: +6.4 pp), because its learned filters capture "
     "stroke-shape differences that HOG's fixed 7×7-cell histograms blur."),
    ("Training cost: ", "the CNN needs 1,979 s (33 min) on 2 CPU cores versus 303 s for the SVM; the SVM is "
     "about 6.5× faster to train and its convex optimisation is deterministic."),
    ("Inference cost and size: ", "the CNN is dramatically cheaper at prediction time — 0.80 ms vs 21.4 ms per "
     "image batched (26× faster), 1.2 ms vs 32.9 ms single-image latency — and 40× smaller on disk (1.6 MB vs "
     "64.3 MB), because the SVM must evaluate 56,041 support vectors against 1,081 one-vs-one classifiers."),
    ("Interpretability / engineering effort: ", "HOG + SVM has interpretable features and no architecture "
     "search, whereas the CNN required manual architecture design, augmentation and schedule tuning."),
])

# =====================================================================
# 7 Discussion
# =====================================================================
doc.add_heading("7  Discussion", level=1)
doc.add_heading("7.1  Why the CNN performs better", level=2)
para(doc, "The CNN learns its features end-to-end: early 3×3 kernels act as oriented edge/stroke detectors, "
          "deeper layers combine them into loops, junctions and stroke endings, and the classifier head can "
          "use spatial context that a 7×7-cell HOG histogram discards. Pooling and augmentation make the CNN "
          "tolerant to the small shifts, rotations and thickness variations that separate writers in EMNIST. "
          "The SVM relies on a fixed descriptor and a global RBF similarity: two glyphs become similar when "
          "their whole 324-dimensional HOG vectors are close, which is fragile when a distinguishing stroke "
          "(e.g. the crossbar of F vs f) shifts by a few pixels. This is consistent with the observed "
          "improvement being largest exactly on the ambiguous, stroke-detail-sensitive classes.")
doc.add_heading("7.2  Error analysis", level=2)
para(doc, "Both models fail on the same small set of visually ambiguous pairs (Table 9, Figure 15). "
          "Three error sources can be distinguished:")
bullets(doc, [
    ("Intrinsic label ambiguity: ", "O vs 0, F vs f, q vs 9, L/1/I. Many misclassified images are, to a human "
     "reader, genuinely ambiguous without context (e.g. an oval O, a 1 with a serif looking like L). A single "
     "isolated character cannot resolve them; language or sequence context would be needed."),
    ("Atypical writing styles: ", "the CNN's error gallery includes thin or slanted strokes (a 9 written like a "
     "Y, an N written like an H, a P written like a D, a 2 written like a Z). These appear only rarely in "
     "training data for that class, so the model's decision boundary is pulled toward the more common shape."),
    ("Preprocessing limits: ", "the 28×28 resolution removes fine details (e.g. the end of a descender) that "
     "distinguish q from 9 or g from 9; thicker strokes from the GUI's 18-pixel brush can also close small gaps "
     "and make a “7” look like a “t” (Figure 6)."),
])
doc.add_heading("7.3  Limitations", level=2)
bullets(doc, [
    "Only a single random seed was trained for the CNN; the reported 89.79 % test accuracy has an uncertainty of "
    "about ±0.2 pp (binomial standard error) from test sampling alone, and run-to-run variation of the order of "
    "a few tenths of a percent is expected.",
    "The SVM hyper-parameter search was run on a 12,000-sample subset for compute reasons; the final model was "
    "refit on all 92,894 training images, so the selected (C, γ) may be slightly sub-optimal for the full set.",
    "SVM 'confidence' in the GUI is a softmax of one-vs-one-aggregated decision values and is not a calibrated "
    "posterior probability.",
    "The CNN was trained on CPU with a modest 395k-parameter architecture; no ensembling, test-time augmentation "
    "or learning-rate warm restarts were used.",
    "EMNIST Balanced is a closed-set, centred, size-normalised benchmark; performance on natural scene text or "
    "multi-character words (string-level accuracy) is not evaluated here.",
])
doc.add_heading("7.4  Possible improvements", level=2)
bullets(doc, [
    "A deeper or wider residual-style CNN (still hand-designed) with global average pooling, trained for more "
    "epochs with mixup or cutmix, could push accuracy above 90 %; on a GPU the training time would drop to minutes.",
    "Ensemble or late fusion of the CNN and SVM (e.g. averaging softmax outputs) could recover part of the "
    "training-time advantage of the SVM while keeping CNN accuracy — although the CNN already dominates on the "
    "classes where they disagree.",
    "Hard-pair training (oversampling O/0, F/f, q/9, L/1/I pairs) or a pairwise verification head could target "
    "the remaining systematic confusions.",
    "For document applications, a sequence model over segmented fields (CRNN / CTC) would give complete-string "
    "accuracy and resolve ambiguous characters from context.",
    "Calibrating the SVM scores (Platt scaling) and adding a rejection threshold would make the GUI confidence "
    "values more trustworthy on out-of-distribution input.",
])

# =====================================================================
# 8 Conclusion
# =====================================================================
doc.add_heading("8  Conclusion", level=1)
para(doc, "This project built two complete, comparable handwritten character recognition systems for the "
          "47-class EMNIST Balanced benchmark and evaluated them under identical conditions. A custom "
          "convolutional neural network designed from scratch in PyTorch achieved 89.79 % test accuracy "
          "(macro F1 89.68 %), outperforming a tuned HOG + RBF-SVM classical baseline (85.51 % accuracy, "
          "85.46 % macro F1) by 4.29 percentage points on the same untouched official test set, while being "
          "26× faster at inference and 40× smaller. The SVM trained faster (303 s vs 1,979 s on 2 CPU cores) and "
          "remains a strong, simple baseline. Residual errors of both models are concentrated in genuinely "
          "ambiguous glyph pairs (O/0, F/f, q/9, L/1/I), which sets a natural ceiling for single-character "
          "recognition. The Tkinter GUI demonstrates the trained models interactively on drawn characters and "
          "loaded images, showing predictions, top-5 probabilities and the 28×28 preprocessed input from both "
          "models side by side.")
para(doc, "Future work should explore deeper hand-designed CNNs, ensembles with the SVM, calibration and "
          "rejection, and sequence-level recognition for full form fields.")

# =====================================================================
# 9 Declaration of AI Usage
# =====================================================================
doc.add_heading("9  Declaration of AI Usage", level=1)
para(doc, "An AI assistant (ClawsGO Science Agent, running on the ClawsGO Science Harness with the ClawsGO 1.5 "
          "Lithium model) was used in this project for the following tasks:")
bullets(doc, [
    "Writing the Python source code for data preparation, model training, evaluation, figure generation and the Tkinter GUI.",
    "Designing the custom CNN architecture and the experimental protocol.",
    "Running the experiments on the cloud host and collecting all numbers, tables and figures reported here.",
    "Drafting this report, including the figures and tables, from the experiment outputs.",
])
para(doc, "All results are produced by executing the code in the repository; the AI assistant did not "
          "fabricate or modify any experimental result. The authors of the project should review the code "
          "and report, verify the results by re-running the pipeline, and remain responsible for the final "
          "submission.")

# =====================================================================
# Appendix
# =====================================================================
doc.add_heading("Appendix A  Repository Structure and How to Reproduce", level=1)
para(doc, "All code and artifacts are in the project folder. To reproduce the entire pipeline from scratch "
          "(the EMNIST zip archive must be present at data/raw_download/gzip.zip):")
for cmd in ["python3 src/prepare_data.py            # single stratified split + train-only stats",
            "python3 src/train_classical.py         # HOG + RBF-SVM (≈ 5 min on 2 CPU cores)",
            "python3 src/train_cnn.py --epochs 16   # Custom CNN (≈ 33 min on 2 CPU cores)",
            "python3 src/evaluate.py                # test-set metrics (final evaluation)",
            "python3 src/make_figures.py            # figures, CSV tables, markdown summary",
            "python3 src/make_diagrams.py           # architecture / workflow / augmentation diagrams",
            "python3 src/gui.py                     # launch the interactive GUI"]:
    p = doc.add_paragraph()
    shade_paragraph(p, "F2F2F2")
    r = p.add_run(cmd)
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
para(doc, "Outputs: artifacts/ contains svm_model.joblib, cnn_best.pt, cnn_meta.json, svm_meta.json, "
          "test_results.json, comparison_summary.json, per_class_metrics.csv and cnn_top_confusions.csv; "
          "figures/ contains all PNG figures used in this report plus the three GUI screenshots.")

# fix zoom attribute required by the OOXML schema
settings = doc.settings.element
for z in settings.findall(qn("w:zoom")):
    if z.get(qn("w:percent")) is None:
        z.set(qn("w:percent"), "100")
doc.save(OUT)
print("saved", OUT)
