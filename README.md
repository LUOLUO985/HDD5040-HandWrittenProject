# Handwritten Character Recognition on EMNIST Balanced

Two models solve the same 47-class handwritten character recognition task on one fixed EMNIST Balanced split:

* **Custom CNN** (PyTorch, defined from scratch) — `src/train_cnn.py`, checkpoint `artifacts/cnn_best.pt`
* **HOG + RBF-SVM** (scikit-learn) — `src/train_classical.py`, model `artifacts/svm_model.joblib`

Final report: `Handwritten_Character_Recognition_Report.docx`

## Results (untouched official test set, 18,800 images)

| Metric | HOG + RBF-SVM | Custom CNN |
|---|---:|---:|
| Accuracy | 85.51 % | **89.79 %** |
| Macro F1 | 85.46 % | **89.68 %** |
| Top-5 accuracy | 98.96 % | **99.70 %** |
| Training time (2 CPU cores) | **302.9 s** | 1,978.9 s |
| Inference (ms/image, batched) | 21.42 | **0.80** |
| Model file size | 64.3 MB | **1.60 MB** |

## Data split (single, stratified, seed 42)

| Subset | Images | Source |
|---|---:|---|
| Train | 92,894 (70 %) | official train partition |
| Validation | 19,906 (15 %) | official train partition |
| Test | 18,800 (15 %) | official EMNIST test partition, untouched |

## Reproduce

```bash
python3 src/prepare_data.py        # expects data/raw/gzip/*.gz (EMNIST gzip.zip extracted)
python3 src/train_classical.py     # SVM (~5 min)
python3 src/train_cnn.py --epochs 16   # CNN (~33 min CPU)
python3 src/evaluate.py            # final test evaluation
python3 src/make_figures.py && python3 src/make_diagrams.py
python3 src/build_report.py        # rebuild the Word report
python3 src/gui.py                 # interactive Tkinter GUI
```

## GUI

`python3 src/gui.py` opens a three-panel Tkinter window: draw a character with the mouse or load an
image (PNG/JPG/BMP/…), press **Recognize**, and see the predicted class, confidence and top-5
probabilities for both models side by side, together with the 28×28 preprocessed input.
