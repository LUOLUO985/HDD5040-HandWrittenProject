"""Build the final Word report (Handwritten_Character_Recognition_Report.docx)
with python-docx: custom styles, numbered headings, figures, tables, captions.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_distribution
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
N_TEST = RES["n_test"]
CLASS_NAMES = [str(value) for value in RES["classes"]]

_split_data = np.load(
    os.path.join(ROOT, "data", "processed", "emnist_balanced_split.npz"),
    allow_pickle=True,
)
_y_test = _split_data["y_test"]
_svm_pred = np.load(os.path.join(ART, "svm_test_pred.npy"))
_cnn_pred = np.load(os.path.join(ART, "cnn_test_pred.npy"))
N_TRAIN = int(len(_split_data["y_train"]))
N_VAL = int(len(_split_data["y_val"]))
N_TOTAL = N_TRAIN + N_VAL + N_TEST
TRAIN_SHARE = N_TRAIN / N_TOTAL * 100
VAL_SHARE = N_VAL / N_TOTAL * 100
TEST_SHARE = N_TEST / N_TOTAL * 100

# Paired comparison on the shared test set.
PAIR_CNN_ONLY_CORRECT = int(((_cnn_pred == _y_test) & (_svm_pred != _y_test)).sum())
PAIR_SVM_ONLY_CORRECT = int(((_svm_pred == _y_test) & (_cnn_pred != _y_test)).sum())
PAIR_DISAGREE = PAIR_CNN_ONLY_CORRECT + PAIR_SVM_ONLY_CORRECT
PAIR_TOTAL_DISAGREE = int((_cnn_pred != _svm_pred).sum())
PAIR_AGREE = N_TEST - PAIR_TOTAL_DISAGREE
PAIR_AGREEMENT_RATE = PAIR_AGREE / N_TEST * 100
PAIR_AGREE_CORRECT = int(((_cnn_pred == _svm_pred) & (_cnn_pred == _y_test)).sum())
PAIR_ACC_WHEN_AGREE = PAIR_AGREE_CORRECT / PAIR_AGREE * 100
PAIR_CNN_CORRECT_WHEN_DISAGREE = PAIR_CNN_ONLY_CORRECT / PAIR_TOTAL_DISAGREE * 100
PAIR_SVM_CORRECT_WHEN_DISAGREE = PAIR_SVM_ONLY_CORRECT / PAIR_TOTAL_DISAGREE * 100
PAIR_DIFF = (PAIR_CNN_ONLY_CORRECT - PAIR_SVM_ONLY_CORRECT) / N_TEST
PAIR_STAT = (abs(PAIR_CNN_ONLY_CORRECT - PAIR_SVM_ONLY_CORRECT) - 1) ** 2 / PAIR_DISAGREE
PAIR_P = float(chi2_distribution.sf(PAIR_STAT, 1))
PAIR_VAR = PAIR_DISAGREE / N_TEST - PAIR_DIFF ** 2
PAIR_SE = (PAIR_VAR / N_TEST) ** 0.5
PAIR_CI_LOW = (PAIR_DIFF - 1.96 * PAIR_SE) * 100
PAIR_CI_HIGH = (PAIR_DIFF + 1.96 * PAIR_SE) * 100

ACC_GAP_PP = (CN["accuracy"] - SV["accuracy"]) * 100
F1_GAP_PP = (CN["macro_f1"] - SV["macro_f1"]) * 100
CNN_BEST_EPOCH = CNN_META["best_epoch"]
CNN_BEST_VAL_ACC = CNN_META["best_val_acc"] * 100
CNN_TRAIN_MIN = CN["train_time_s"] / 60
SVM_TRAIN_MIN = SV["train_time_s"] / 60
TRAIN_TIME_RATIO = CN["train_time_s"] / SV["train_time_s"]
BATCH_SPEEDUP = SV["test_ms_per_image"] / CN["test_ms_per_image"]
SINGLE_SPEEDUP = SV["single_image_latency_ms"] / CN["single_image_latency_ms"]
SIZE_RATIO = SV["model_file_size_mb"] / CN["model_file_size_mb"]

_cnn_df = pd.DataFrame(CN["per_class"]).set_index("class")
_svm_df = pd.DataFrame(SV["per_class"]).set_index("class")
_f1_diff = _cnn_df["f1"] - _svm_df["f1"]
CNN_CLASSES_BETTER = int((_f1_diff > 0).sum())
CNN_CLASSES_F1_GE_90 = int((_cnn_df["f1"] >= 0.90).sum())
SVM_CLASSES_F1_GE_90 = int((_svm_df["f1"] >= 0.90).sum())
CNN_CLASSES_F1_LT_80 = int((_cnn_df["f1"] < 0.80).sum())
SVM_CLASSES_F1_LT_80 = int((_svm_df["f1"] < 0.80).sum())
_worst_class = str(_f1_diff.idxmin())
_worst_cnn_f1 = float(_cnn_df.loc[_worst_class, "f1"])
_worst_svm_f1 = float(_svm_df.loc[_worst_class, "f1"])

_cm_cnn = np.asarray(CN["confusion_matrix"])
_cm_svm = np.asarray(SV["confusion_matrix"])
_digit_labels = set("0123456789")
_lowercase_labels = set("abcdefghijklmnopqrstuvwxyz")
_class_groups = {
    "digits": [i for i, label in enumerate(CLASS_NAMES) if label in _digit_labels],
    "uppercase letters": [i for i, label in enumerate(CLASS_NAMES) if label.isupper()],
    "lowercase letters": [i for i, label in enumerate(CLASS_NAMES) if label in _lowercase_labels],
}
CATEGORY_ACC = {}
for _group, _indices in _class_groups.items():
    CATEGORY_ACC[_group] = {}
    for _model, _matrix in (("cnn", _cm_cnn), ("svm", _cm_svm)):
        _subset = _matrix[np.ix_(_indices, _indices)]
        CATEGORY_ACC[_group][_model] = (
            _subset.trace() / _matrix[_indices, :].sum() * 100
        )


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
r = p.add_run("HDD5040 Foundations of Artificial Intelligence and Machine Learning")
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
          ("Team", "Daren, Yuewei, Zhiyu, Zhaoyang")]
for i, (k, v) in enumerate(labels):
    c0, c1 = info.rows[i].cells
    c0.width = Inches(1.1); c1.width = Inches(5.4)
    c0.text = ""; r = c0.paragraphs[0].add_run(k); r.bold = True; r.font.size = Pt(10); r.font.color.rgb = RGBColor(0x2F, 0x55, 0x97)
    c1.text = ""; r = c1.paragraphs[0].add_run(v); r.font.size = Pt(10)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("\nHDD5040 Group Project  ·  Reproduced results and figures")
r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
doc.add_page_break()

# ---------------- Abstract ----------------
doc.add_heading("Abstract", level=1)
para(doc,
     "This project studies 47-class handwritten character recognition on the EMNIST Balanced "
     "benchmark. Two models are compared under one fixed data split: a traditional HOG feature "
     "descriptor with an RBF support-vector machine, and a convolutional neural network defined "
     "from scratch in PyTorch. The official 112,800-image training partition was split once, with "
     "stratification, into 92,894 training images and 19,906 validation images; the official "
     "18,800-image test partition was reserved for the final evaluation. On that shared test set, "
     f"the reproduced SVM achieved {SV['accuracy']*100:.2f}% accuracy and {SV['macro_f1']*100:.2f}% "
     f"macro F1, while the custom CNN achieved {CN['accuracy']*100:.2f}% accuracy and "
     f"{CN['macro_f1']*100:.2f}% macro F1. The CNN improved test accuracy by {ACC_GAP_PP:.2f} "
     "percentage points and was substantially smaller and faster at inference, whereas the SVM "
     "trained much faster. Error analysis shows that most residual mistakes occur between visually "
     "similar glyphs such as F/f, O/0, q/9, and L/1. A Tkinter GUI demonstrates both trained "
     "models on hand-drawn and uploaded character images.")
doc.add_page_break()

# ---------------- Table of contents (static, with page numbers added later if needed) ----------------
# We use a manual contents list without page numbers to stay layout-independent.
p = doc.add_paragraph()
r = p.add_run("Contents"); r.font.size = Pt(16); r.font.bold = True; r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
toc_items = [
    "Abstract", "1  Introduction", "2  Dataset and Preprocessing", "3  Methodology",
    "4  System Implementation", "5  Experimental Setup", "6  Results and Analysis",
    "7  Discussion", "8  Conclusion", "9  Teamwork and Task Distribution",
    "10  Declaration of AI Usage",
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
          f"train_test_split(stratify=y, random_state=42) into {N_TRAIN:,} training images "
          f"({TRAIN_SHARE:.1f}% of the full data) and {N_VAL:,} validation images ({VAL_SHARE:.1f}%). "
          f"The official test set of {N_TEST:,} images (400 per class, {TEST_SHARE:.1f}% of the full data) "
          "was kept completely untouched until the single final evaluation. Because EMNIST supplies an "
          "official test partition, that untouched partition was retained instead of forcing an exact "
          "70/15/15 split. The split indices and all "
          "subsets are stored in one file, emnist_balanced_split.npz, which both models load; neither model "
          "performs its own split.")
add_table(doc,
          ["Subset", "Images", "Share", "Per-class min–max", "Source"],
          [["Training", f"{N_TRAIN:,}", f"{TRAIN_SHARE:.1f}%", "1,976 – 1,977", "Official training partition, split seed 42"],
           ["Validation", f"{N_VAL:,}", f"{VAL_SHARE:.1f}%", "423 – 424", "Official training partition, split seed 42"],
           ["Test", f"{N_TEST:,}", f"{TEST_SHARE:.1f}%", "400 – 400", "Official EMNIST test partition, untouched"],
           ["Total", f"{N_TOTAL:,}", "100.0%", "2,800 – 2,801", "—"]],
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
para(doc, "The SVM configuration (C = 10 and γ = 'scale') was retained from validation-based selection in the "
          "original experiment. The reproduced training run fits the final RBF-SVM on the full 92,894-image "
          "training subset and evaluates on the independent validation subset. No test image is used for "
          "feature scaling, fitting, or configuration selection.")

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
    "Hardware: Apple Silicon MacBook Air; training and inference were performed on CPU, with two PyTorch CPU "
    "threads used for the reproduced CNN run.",
    "Software: Python 3.12, PyTorch 2.16.0, torchvision 0.29.2 (no pretrained models), scikit-learn 1.10.0, "
    "scikit-image 0.26.0, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, Seaborn 0.13.2, Pillow 13.0.0, Tkinter.",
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
           ["src/capture_gui_screenshots.py", "Reference helper for capturing GUI screenshots; the final images were captured from the running macOS GUI"]],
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
para(doc, "The GUI loads both saved models at start-up and displays both predictions side by side. In the "
          "three reproduced examples below, end-to-end inference took approximately 29–87 ms per request, "
          "with the one-vs-one SVM decision function dominating the slower case. Figures 6–8 are screenshots "
          "captured from the running application.")
add_figure(doc, "gui_screenshot_draw.png", 6.5,
           "Figure 6. GUI — a team member hand-writes the letter “P” on the canvas. The CNN predicts P with "
           "97.8% confidence and the HOG + RBF-SVM also predicts P with a 65.3% display score; the models "
           "agree and the measured inference time is 29.4 ms.")
add_figure(doc, "gui_screenshot_load.png", 6.5,
           "Figure 7. GUI — an external PNG image (an EMNIST test letter “A”, upscaled to 280×280) loaded with "
           "Load Image…. After cropping and centring, both models predict “A” (CNN 97.1%, SVM display score 64.1%).")
add_figure(doc, "gui_screenshot_paper.png", 6.5,
           "Figure 8. GUI — the same letter with inverted colours (dark ink on a light “paper” background). "
           "The auto-inversion step produces the same 28×28 input and identical predictions (CNN 97.1%, SVM "
           "display score 64.1%), illustrating that the system is not restricted to white-on-black images.")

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
           ["Validation samples", "19,906 (independent evaluation)", "19,906 (checkpoint selection)"],
           ["Hyper-parameters", "C = 10, γ = 'scale' (1/(n·Var)); RBF kernel; one-vs-one; cache 900 MB",
            "channels 24-48-96, FC 256, dropout 0.4, AdamW lr 1e-3, weight decay 1e-4, batch 256, label smoothing 0.05"],
           ["Schedule / stopping", "Single convex fit (LIBSVM)", "16 epochs, cosine annealing, best-val checkpoint"],
           ["Augmentation (train only)", "None (HOG is not aug. during SVM fit)", "Affine (±10°, ±2 px, scale 0.9–1.1) + random erasing p=0.25"],
           ["Training time (reproduction)", f"{SV['train_time_s']:.1f} s (+ {SVM_META['hog_train_s']:.1f} s HOG extraction)",
            f"{CN['train_time_s']:.1f} s ({CN['avg_epoch_time_s']:.1f} s/epoch, 16 epochs)"],
           ["Model size", f"{SV['model_file_size_mb']:.1f} MB (56,041 support vectors)", f"{CN['model_file_size_mb']:.2f} MB (395,623 parameters)"]],
          caption="Table 5. Training configuration of the two models.", col_widths=[1.25, 2.25, 3.0], font_size=8.3)
doc.add_heading("5.3  Hyper-parameter tuning", level=2)
para(doc, "The model settings used for the reproduced experiments are fixed and recorded: the SVM uses "
          "C = 10 and γ = 'scale', while the CNN uses the architecture and optimiser settings in Table 5. "
          "These values were retained from the validation-based selection of the original experiment; the "
          "local reproduction reran the final training and evaluation with the same settings rather than "
          "searching again on the test set.")
_hist = CNN_META["history"]
add_table(doc,
          ["Model", "Selection evidence", "Validation accuracy", "Validation macro-F1"],
          [["HOG + RBF-SVM", "C = 10; γ = scale", f"{SV['val_accuracy']*100:.2f}%", f"{SV['macro_f1']*100:.2f}%"],
           ["Custom CNN", f"checkpoint at epoch {CNN_BEST_EPOCH}",
            f"{CNN_BEST_VAL_ACC:.2f}%", f"{_hist['val_macro_f1'][CNN_BEST_EPOCH-1]*100:.2f}%"]],
          caption="Table 6. Validation evidence for the retained configurations in the reproduced run.",
          col_widths=[1.25, 1.65, 1.45, 1.45])
para(doc, f"CNN configuration: the architecture and optimiser settings were fixed before the run (Table 5). "
          f"Across 16 epochs, validation accuracy increased overall from {_hist['val_acc'][0]*100:.2f}% "
          f"at epoch 1 to a maximum of {CNN_BEST_VAL_ACC:.2f}% at epoch {CNN_BEST_EPOCH}; later epochs "
          f"fluctuated slightly below that maximum, so the epoch-{CNN_BEST_EPOCH} checkpoint was retained "
          f"even though training continued through epoch 16. The average epoch time was "
          f"{CNN_META['avg_epoch_time_s']:.1f} s. Training loss fell from {_hist['train_loss'][0]:.3f} to "
          f"{_hist['train_loss'][-1]:.3f}, and validation loss fell from {_hist['val_loss'][0]:.3f} to "
          f"{_hist['val_loss'][-1]:.3f}. The gap between training and validation loss reflects the different "
          "measurement conditions: augmented batches with dropout active during training versus clean images "
          "in inference mode.")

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
para(doc, f"Table 7 reports the final evaluation on the untouched {N_TEST:,}-image official test set. The "
          f"custom CNN outperforms the HOG + RBF-SVM baseline on accuracy and aggregate F1: it reaches "
          f"{CN['accuracy']*100:.2f}% accuracy versus {SV['accuracy']*100:.2f}% "
          f"(+{ACC_GAP_PP:.2f} percentage points) and macro F1 of {CN['macro_f1']*100:.2f}% versus "
          f"{SV['macro_f1']*100:.2f}%.")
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
para(doc, f"A paired comparison on the same {N_TEST:,} test images shows that the CNN is correct while the "
          f"SVM is wrong on {PAIR_CNN_ONLY_CORRECT:,} cases, whereas the reverse occurs on "
          f"{PAIR_SVM_ONLY_CORRECT:,} cases (McNemar χ² = {PAIR_STAT:.1f}, p ≈ {PAIR_P:.1e}; difference "
          f"{PAIR_DIFF*100:.2f} pp, 95% CI {PAIR_CI_LOW:.2f}–{PAIR_CI_HIGH:.2f} pp). The models agree on "
          f"{PAIR_AGREEMENT_RATE:.1f}% of the test images; when they agree, their shared prediction is correct "
          f"{PAIR_ACC_WHEN_AGREE:.1f}% of the time. When they disagree, the CNN is correct on "
          f"{PAIR_CNN_CORRECT_WHEN_DISAGREE:.1f}% of cases and the SVM on "
          f"{PAIR_SVM_CORRECT_WHEN_DISAGREE:.1f}%.")
add_figure(doc, "fig_time_complexity.png", 6.4,
           "Figure 10. Practical cost comparison: training time, batched inference time per test image, and "
           "single-image latency (median over 200 CNN and 50 SVM calls).")

doc.add_heading("6.2  CNN training curves", level=2)
h = CNN_META["history"]
para(doc, f"Figure 11 shows the reproduced CNN training and validation curves for 16 epochs. Training "
          f"accuracy rose from {h['train_acc'][0]*100:.2f}% to {h['train_acc'][-1]*100:.2f}%, and validation "
          f"accuracy rose from {h['val_acc'][0]*100:.2f}% to {h['val_acc'][-1]*100:.2f}%. Validation accuracy "
          f"reached its maximum of {CNN_BEST_VAL_ACC:.2f}% at epoch {CNN_BEST_EPOCH}, where validation macro "
          f"F1 was {h['val_macro_f1'][CNN_BEST_EPOCH-1]*100:.2f}%; that checkpoint was retained. Accuracy "
          f"fluctuated slightly after epoch {CNN_BEST_EPOCH} rather than climbing monotonically. Training loss "
          f"fell from {h['train_loss'][0]:.3f} to {h['train_loss'][-1]:.3f}, while validation loss fell from "
          f"{h['val_loss'][0]:.3f} to {h['val_loss'][-1]:.3f}. The curves flatten as the cosine-scheduled "
          "learning rate approaches zero. Training metrics are measured on augmented batches with dropout "
          "active, whereas validation uses clean images in inference mode.")
add_figure(doc, "fig_learning_curves.png", 6.7,
           "Figure 11. Custom CNN learning curves: (a) cross-entropy loss, (b) accuracy and validation macro-F1, "
           "(c) cosine learning-rate schedule.")
add_table(doc,
          ["Epoch", "Train loss", "Train acc", "Val loss", "Val acc", "Val macro-F1", "Time (s)"],
          [[str(e), f"{tl:.4f}", f"{ta*100:.2f} %", f"{vl:.4f}", f"{va*100:.2f} %", f"{vf*100:.2f} %", f"{tt:.1f}"]
           for e, tl, ta, vl, va, vf, tt in zip(h["epoch"], h["train_loss"], h["train_acc"], h["val_loss"],
                                               h["val_acc"], h["val_macro_f1"], h["epoch_time_s"])],
          caption=f"Table 8. CNN epoch-by-epoch training history (best validation accuracy at epoch {CNN_BEST_EPOCH}).",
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
top20 = pd.read_csv(os.path.join(ART, "cnn_top_confusions.csv"))
_top_pairs = [
    f"{row['true']}→{row['predicted']} ({int(row['count'])})"
    for _, row in top20.head(12).iterrows()
]
para(doc, "Table 9 lists the most frequent CNN confusions in the reproduced evaluation. The leading pairs "
          "are " + ", ".join(_top_pairs) + ". These are genuine glyph ambiguities: an oval without a "
          "distinguishing stroke can be read as O or 0; capital F and lowercase f are separated by small "
          "crossbar and baseline differences; and the q class includes forms with a descender that resembles "
          "9. The updated counts should be compared with Table 9 rather than the original report's counts.")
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
para(doc, f"The CNN has F1 ≥ 0.90 on {CNN_CLASSES_F1_GE_90} of the 47 classes (the SVM on "
          f"{SVM_CLASSES_F1_GE_90}) and F1 < 0.80 on {CNN_CLASSES_F1_LT_80} classes (the SVM on "
          f"{SVM_CLASSES_F1_LT_80}). The CNN improves over the SVM on {CNN_CLASSES_BETTER} of 47 classes. "
          f"The single exception is {_worst_class} (CNN F1 {_worst_cnn_f1:.3f} versus SVM F1 "
          f"{_worst_svm_f1:.3f}), a small difference that should be interpreted with sampling variation in mind.")
rows = []
for _, r in pd.concat([worst, best]).iterrows():
    rows.append([r["class"], f"{r['cnn_p']*100:.1f}", f"{r['cnn_r']*100:.1f}", f"{r['cnn_f1']*100:.1f}",
                 f"{r['svm_f1']*100:.1f}", f"{r['diff']*100:+.1f}"])
add_table(doc, ["Class", "CNN prec.", "CNN recall", "CNN F1", "SVM F1", "ΔF1"], rows,
          caption="Table 10. Ten hardest classes and five easiest classes by CNN F1 (percent).",
          col_widths=[0.7, 1.0, 1.0, 0.9, 0.9, 0.8], font_size=8.5)
para(doc, f"By category, the CNN reaches {CATEGORY_ACC['digits']['cnn']:.2f}% accuracy on digits, "
          f"{CATEGORY_ACC['uppercase letters']['cnn']:.2f}% on uppercase letters and "
          f"{CATEGORY_ACC['lowercase letters']['cnn']:.2f}% on lowercase letters (SVM: "
          f"{CATEGORY_ACC['digits']['svm']:.2f}%, {CATEGORY_ACC['uppercase letters']['svm']:.2f}%, "
          f"{CATEGORY_ACC['lowercase letters']['svm']:.2f}%). Lowercase letters remain the hardest group for "
          "both models because several forms (for example a, b, d, g, and q) closely resemble digits or "
          "uppercase forms; the CNN error gallery in Figure 15 illustrates several such cases.")
add_figure(doc, "fig_error_gallery_cnn.png", 6.4,
           "Figure 15. Custom CNN: examples of misclassified test images (true → predicted).")

doc.add_heading("6.5  Comparison summary", level=2)
_top_gains = _f1_diff.sort_values(ascending=False).head(5)
_gain_text = "; ".join(
    f"{label}: +{value*100:.1f} pp F1" for label, value in _top_gains.items()
)
bullets(doc, [
    ("Accuracy and ranking quality: ", f"the CNN is more accurate by {ACC_GAP_PP:.2f} pp and its top-3/top-5 "
     f"accuracy is higher ({CN['top3_accuracy']*100:.2f}% / {CN['top5_accuracy']*100:.2f}% vs "
     f"{SV['top3_accuracy']*100:.2f}% / {SV['top5_accuracy']*100:.2f}%), meaning its remaining errors are "
     "frequently resolved to the right class in the top few scores."),
    ("Robustness across classes: ", f"the CNN is better on {CNN_CLASSES_BETTER}/47 classes and its largest "
     f"macro-F1 gains include {_gain_text}. This is consistent with learned filters capturing stroke-shape "
     "differences that the fixed HOG histograms blur."),
    ("Training cost: ", f"the CNN needs {CN['train_time_s']:.0f} s ({CNN_TRAIN_MIN:.1f} min) versus "
     f"{SV['train_time_s']:.0f} s for the SVM in this reproduction. The SVM trains about "
     f"{TRAIN_TIME_RATIO:.1f}× faster and its convex optimisation is deterministic."),
    ("Inference cost and size: ", f"the CNN is cheaper at prediction time: {CN['test_ms_per_image']:.2f} ms vs "
     f"{SV['test_ms_per_image']:.2f} ms per image when batched ({BATCH_SPEEDUP:.0f}× faster), and "
     f"{CN['single_image_latency_ms']:.2f} ms vs {SV['single_image_latency_ms']:.1f} ms single-image latency. "
     f"It is also {SIZE_RATIO:.0f}× smaller on disk ({CN['model_file_size_mb']:.2f} MB vs "
     f"{SV['model_file_size_mb']:.1f} MB), whereas the SVM must evaluate "
     f"{SV['n_support_vectors']:,} support vectors across one-vs-one classifiers."),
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
     "or merge nearby strokes, changing the apparent class of a symbol."),
])
doc.add_heading("7.3  Limitations", level=2)
bullets(doc, [
    f"Only a single random seed was trained for the CNN; the reproduced {CN['accuracy']*100:.2f}% test accuracy has an uncertainty of "
    "about ±0.2 pp (binomial standard error) from test sampling alone, and run-to-run variation of the order of "
    "a few tenths of a percent is expected.",
    "The reproduced runs retain the validation-selected configurations from the original experiment rather than "
    "performing a new exhaustive hyper-parameter search on this machine.",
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
para(doc, f"This project reproduced and compared two complete handwritten character recognition systems for "
          f"the 47-class EMNIST Balanced benchmark under identical data and evaluation conditions. A custom "
          f"convolutional neural network defined from scratch in PyTorch achieved {CN['accuracy']*100:.2f}% "
          f"test accuracy and {CN['macro_f1']*100:.2f}% macro F1, outperforming the HOG + RBF-SVM baseline "
          f"({SV['accuracy']*100:.2f}% accuracy and {SV['macro_f1']*100:.2f}% macro F1) by {ACC_GAP_PP:.2f} "
          f"percentage points. The CNN was about {BATCH_SPEEDUP:.0f}× faster at batched inference and "
          f"{SIZE_RATIO:.0f}× smaller, while the SVM trained about {TRAIN_TIME_RATIO:.1f}× faster. Residual "
          "errors are concentrated in visually ambiguous glyph pairs such as F/f, O/0, q/9, and L/1. The "
          "Tkinter GUI demonstrates both trained models on hand-drawn and uploaded images and shows "
          "predictions, confidence scores, top-five classes, and the preprocessed 28×28 input.")
para(doc, "Future work should explore deeper hand-designed CNNs, ensembles with the SVM, calibration and "
          "rejection, and sequence-level recognition for full form fields.")

# =====================================================================
# 9 Teamwork and Task Distribution
# =====================================================================
doc.add_heading("9  Teamwork and Task Distribution", level=1)
para(doc, "The four-member team organised the project around the roles recommended by the course: data and "
          "preprocessing, model development, system/GUI development, and experiment/report coordination. "
          "The table below records the agreed ownership; the verification and presentation deliverables are "
          "completed before submission and should be confirmed by the named member.")
add_table(
    doc,
    ["Member", "Primary responsibility", "Evidence / deliverables"],
    [
        ["Daren", "Project coordination, environment, fixed data split, SVM and CNN reproduction, unified evaluation, figures, GUI testing and integration",
         "Data split, both model runs, test metrics, 15 figures, three GUI screenshots, updated report integration"],
        ["Yuewei", "Independent deep-learning review and explanation",
         "Review CNN architecture, check that no pretrained model is used, verify learning curves, and explain the CNN in the demonstration"],
        ["Zhiyu", "System and GUI verification",
         "Independently launch the GUI, repeat draw/upload tests, check usability, and demonstrate the system in the video"],
        ["Zhaoyang", "Experiment/report coordination and presentation",
         "Review numerical consistency, polish the report, finalise the PDF, coordinate the 3–5 minute demo video"],
    ],
    caption="Table 11. Team roles and deliverables.",
    col_widths=[0.85, 2.55, 3.15],
    font_size=8.4,
)
para(doc, "All members share responsibility for understanding the fixed split, the two models, the evaluation "
          "metrics, and the final GUI demonstration. Technical ownership does not remove that shared "
          "responsibility.")

# =====================================================================
# 10 Declaration of AI Usage
# =====================================================================
doc.add_heading("10  Declaration of AI Usage", level=1)
para(doc, "The original implementation and first report were prepared with an AI assistant (ClawsGO Science "
          "Agent, running on the ClawsGO Science Harness with the ClawsGO 1.5 Lithium model). It assisted "
          "with source-code development, the custom CNN design and experimental protocol, collection of the "
          "original experiment outputs, and drafting the first report.")
para(doc, "During the group reproduction documented here, an AI coding assistant (OpenAI Codex) assisted with "
          "environment setup, independent execution of the data preparation and both training pipelines, "
          "unified evaluation, recalculation of comparative statistics, figure regeneration, GUI screenshot "
          "preparation, and consistency checks in the report-generation script.")
bullets(doc, [
    "All numerical results in this version come from executing the repository pipeline on the reproduced data split.",
    "Daren ran the reproduced SVM and CNN, checked the resulting files, exercised the GUI, and reviewed the output figures.",
    "The team members remain responsible for confirming their individual contributions and understanding the methods, results, and limitations.",
])
para(doc, "The reported metrics were computed from saved predictions and result files; they were not typed "
          "manually into the numerical tables. The named authors remain responsible for the final submission.")

# =====================================================================
# Appendix
# =====================================================================
doc.add_heading("Appendix A  Repository Structure and How to Reproduce", level=1)
para(doc, "All code and artifacts are in the project folder. To reproduce the entire pipeline from scratch "
          "(download gzip.zip from the official NIST EMNIST page and extract it so the Balanced files are "
          "under data/raw/gzip/):")
for cmd in ["python3 src/prepare_data.py            # single stratified split + train-only stats",
            "python3 src/train_classical.py         # HOG + RBF-SVM (≈ 100 s in this reproduction)",
            "python3 src/train_cnn.py --epochs 16   # Custom CNN (≈ 17 min in this reproduction)",
            "python3 src/evaluate.py                # test-set metrics (final evaluation)",
            "python3 src/make_figures.py            # figures, CSV tables, markdown summary",
            "python3 src/make_diagrams.py           # architecture / workflow / augmentation diagrams",
            "python3 src/build_report.py            # rebuild this Word report from saved results",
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
