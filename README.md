# Handwritten Character Recognition on EMNIST Balanced

HDD5040 group project comparing two 47-class handwritten-character recognition models on one
fixed EMNIST Balanced split:

- **Custom CNN** — a convolutional network defined from scratch in PyTorch.
- **HOG + RBF-SVM** — a classical baseline implemented with scikit-image and scikit-learn.
- **Tkinter GUI** — draw a character or load an image and see both models' predictions.

The report is generated with `src/build_report.py`.

## Team roles

| Member | Responsibility |
|---|---|
| Daren | Project coordination, environment, fixed data split, SVM and CNN reproduction, evaluation, figures, GUI verification, report integration |
| Yuewei | Independent CNN review, verification that no pretrained model is used, learning-curve review, CNN explanation |
| Zhiyu | GUI verification, usability checks, live demonstration |
| Zhaoyang | Report coordination, numerical consistency checks, PDF finalisation, demo-video preparation |

The intended workflow is that every member can explain the data split, both models, the main results,
and how to use the GUI.

## Reproduced results

Both models were evaluated on the same untouched official test set.

| Metric | HOG + RBF-SVM | Custom CNN |
|---|---:|---:|
| Test accuracy | 85.51% | **89.69%** |
| Top-3 accuracy | 98.04% | **99.32%** |
| Top-5 accuracy | 98.96% | **99.64%** |
| Macro precision | 85.53% | **89.82%** |
| Macro recall | 85.51% | **89.69%** |
| Macro F1 | 85.46% | **89.57%** |
| Validation accuracy | 86.05% | **89.97%** |
| Training time | **99.9 s** | 1,029.1 s |
| Batched inference | 6.279 ms/image | **0.240 ms/image** |
| Single-image latency | 11.1 ms | **0.43 ms** |
| Model file size | 64.3 MB | **1.60 MB** |
| Parameters / support vectors | 56,041 SVs | 395,623 params |

CNN test accuracy decreased by about 0.11 percentage points relative to the original experiment
(89.79%), because the reproduced run selected its best validation checkpoint at epoch 12 rather than
epoch 16. The main conclusion is unchanged.

## Dataset

Dataset: **EMNIST Balanced**, 47 classes, 28×28 grayscale images.

Official source: <https://www.nist.gov/itl/products-and-services/emnist-dataset>

Direct archive used for this reproduction:
<https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip>

The public dataset is not committed to Git. Download `gzip.zip` and extract it so the following files
exist in this exact directory:

```text
data/raw/gzip/
├── emnist-balanced-mapping.txt
├── emnist-balanced-train-images-idx3-ubyte.gz
├── emnist-balanced-train-labels-idx1-ubyte.gz
├── emnist-balanced-test-images-idx3-ubyte.gz
└── emnist-balanced-test-labels-idx1-ubyte.gz
```

From the project root, the archive can be downloaded and extracted with:

```bash
mkdir -p data/raw_download data/raw
curl -L --fail --continue-at - \
  -o data/raw_download/gzip.zip \
  https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip
unzip -q data/raw_download/gzip.zip -d data/raw
```

`prepare_data.py` then reads `data/raw/gzip/*.gz` and creates:

```text
data/processed/emnist_balanced_split.npz
data/processed/preprocessing_stats.json
```

The official 112,800-image training partition is split once, with stratification and seed 42:

- Training: 92,894 images
- Validation: 19,906 images
- Official test: 18,800 images, untouched until final evaluation
- Total: 131,600 images, giving approximately 70.6% / 15.1% / 14.3%

The official test partition is retained as provided by EMNIST instead of forcing an exact
70/15/15 split.

## Environment

Use Python 3.12. With Conda:

```bash
conda create -n hdd5040 --override-channels -c conda-forge python=3.12 pip -y
conda activate hdd5040
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check the dependencies, including Tkinter:

```bash
python -c "import numpy, pandas, matplotlib, seaborn, torch, torchvision, sklearn, skimage, joblib, PIL, docx, tkinter; print('Environment OK')"
```

## Reproduce

Run all commands from the project root with the project environment activated:

```bash
python src/prepare_data.py
python src/train_classical.py
python src/train_cnn.py --epochs 16
python src/evaluate.py
python src/make_figures.py
python src/make_diagrams.py
python src/build_report.py
```

The CNN uses only training-set augmentation and selects the best checkpoint by validation accuracy.
The test partition is not used for fitting, augmentation, hyper-parameter selection, or model
selection.

The full training run is much faster on a GPU, but the reported reproduction was performed on CPU.

## Model files

The trained weights are intentionally excluded from Git:

```text
artifacts/svm_model.joblib
artifacts/cnn_best.pt
```

They are produced by the two training commands and should be distributed through the group's shared
drive or included in the final submission ZIP so the GUI runs without retraining. The accompanying
metadata files (`svm_meta.json`, `cnn_meta.json`) are committed for traceability.

## GUI

After the processed data and both model files are in place:

```bash
python src/gui.py
```

The Tkinter window supports:

1. Drawing a character with the mouse.
2. Loading a PNG/JPG/BMP/GIF/TIFF image.
3. Viewing the preprocessed 28×28 input.
4. Running both models and viewing predicted class, confidence/display score, and top-5 classes.

Report screenshots:

- `figures/gui_screenshot_draw.png` — hand-written letter P
- `figures/gui_screenshot_load.png` — white-on-black A
- `figures/gui_screenshot_paper.png` — black-on-white A after automatic inversion

The SVM GUI score is a softmax applied to aggregated one-vs-one decision scores for display; it is
not a calibrated posterior probability.

## Repository layout

```text
src/                  Data, training, evaluation, figures, report and GUI code
artifacts/            Metrics, metadata, predictions and trained weights (weights ignored by Git)
figures/              Report figures and GUI screenshots
demo_images/          Input images used to demonstrate image upload
report/               Final PDF report (created before submission)
demo/                 Demo video (created before submission)
requirements.txt      Reproduced Python dependencies
```

The final submission should contain source code, both model weights, `requirements.txt`, README,
PDF report, and a 3–5 minute demonstration video. Do not include the public EMNIST data, `.venv/`,
`.git/`, caches, or large prediction-array intermediates.
