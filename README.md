# 🧠 Brain Tumor Detection from MRI Images

**AMIT – AI & Data Science Diploma · Graduation Project**

A Convolutional Neural Network (CNN), built from scratch in PyTorch, that classifies brain MRI scans into **4 classes**: **glioma**, **meningioma**, **pituitary tumor** and **no tumor**.

### 🚀 Live demo: [huggingface.co/spaces/yahiaelgayarrr/brain-tumor-detection-AMIT](https://huggingface.co/spaces/yahiaelgayarrr/brain-tumor-detection-AMIT)

Upload an MRI image (or click a sample) and get the prediction. The model runs in your browser (ONNX Runtime Web), so no image is uploaded to a server.

| Metric (test set, 995 images) | Baseline (Logistic Regression) | **Final model (CNN)** |
|---|---|---|
| Accuracy | 79.7% | **97.3%** |
| Precision (macro) | 0.784 | **0.967** |
| Recall (macro) | 0.816 | **0.976** |
| F1-score (macro) | 0.792 | **0.971** |
| ROC-AUC (one-vs-rest) | 0.927 | **0.998** |

---

## Dataset

[**BRISC 2025**](https://www.kaggle.com/datasets/briscdataset/brisc2025) ([paper](https://arxiv.org/abs/2506.14318)): 6,000 T1-weighted brain MRI slices checked by radiologists, split into 5,000 train and 1,000 test images, from axial, coronal and sagittal views.

| Class | Train | Test |
|---|---|---|
| Glioma | 1,147 | 254 |
| Meningioma | 1,329 | 306 |
| No tumor | 1,067 | 140 |
| Pituitary | 1,457 | 300 |

The dataset is not included in this repo. Download it from Kaggle and unzip it so you get `data/brisc2025/classification_task/train` and `.../test`.

## How the project follows the AMIT data rules

| Step | What was done |
|---|---|
| 1. Load & explore | Built a table of all images. Checked shape, data types, image sizes (mostly 512×512, some other sizes) and color modes (mix of grayscale and RGB, all converted to grayscale) |
| 2. Duplicates | MD5 hashing of every file: **50 duplicates** removed, including **9 training images that were also in the test set** (data leakage) |
| 3. Missing values | No missing values and no corrupted images |
| 4. Outliers | IQR and Z-score on brightness, contrast and file size. **2.7%** extreme outliers (\|z\| > 3) removed from the training set only. Size differences handled by resizing to 128×128 |
| 5. Visualizations | 8 plots: class balance (bar + pie), test balance, sample images, size/brightness distributions, correlation heatmap, pairplot, problems summary |
| 6. Imbalance | Smallest/largest class ratio = 0.68, handled with **class weights** in the loss (before/after plot) |
| 7. Over/underfitting | Data augmentation, Dropout, L2 (weight decay), BatchNorm, ReduceLROnPlateau, early stopping, learning curves. Train 99.5% / Val 98.3% / Test 97.3% |
| 8. Evaluation | Accuracy, precision, recall, F1, ROC-AUC, classification report, confusion matrix, ROC curves, **baseline vs. final model** |

## Model

```
4 × [Conv3×3 → BN → ReLU → Conv3×3 → BN → ReLU → MaxPool]   (32 → 64 → 128 → 256 filters)
Global Average Pooling → Dropout(0.5) → Dense(128) → ReLU → Dropout(0.3) → Dense(4)
```

- **Input:** 128×128 grayscale image
- **Optimizer:** AdamW (lr 1e-3, weight decay 1e-4)
- **Loss:** weighted cross-entropy
- **Training:** up to 40 epochs, batch size 32, trained on an NVIDIA RTX 5070 Laptop GPU

## Project structure

```
├── brain_tumor_detection.ipynb   # full notebook: cleaning, EDA, training, evaluation
├── app.py                        # Gradio web app to run locally (upload an MRI → prediction)
├── web/index.html                # browser version of the app (deployed on Hugging Face Spaces)
├── models/brain_tumor_cnn.pth    # trained model weights (PyTorch)
├── models/brain_tumor_cnn.onnx   # same model exported to ONNX (used by the web demo)
├── samples/                      # one test image per class, used as demo samples
├── requirements.txt
└── data/                         # dataset (not in the repo, download from Kaggle)
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. Put the dataset in `data/` (see above).
2. Open `brain_tumor_detection.ipynb`, select the `.venv` kernel and click **Run All**.
3. Start the web app:

```bash
.venv\Scripts\python.exe app.py
```

Then open the local link it prints, upload an MRI image, and get the predicted class with its probabilities.

---

> ⚠️ For learning purposes only. This is not a medical diagnosis tool.

**Author:** Yahia El Gayar
