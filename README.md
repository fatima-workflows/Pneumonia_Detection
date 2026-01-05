# Pneumonia Detection from Chest X‑ray Images using CNN

This repository contains an end‑to‑end deep learning project to classify chest X‑ray images into two classes: `NORMAL` and `PNEUMONIA`.

The goal is to explore how **Convolutional Neural Networks (CNNs)** can assist in automatic pneumonia detection from medical imaging. This project is for educational and experimental purposes only, not for clinical use.

---

## 1. Dataset

Public Chest X‑ray dataset (Pneumonia vs Normal), split into:
- Train set
- Validation set
- Test set

Each image is preprocessed to:
- Resize to a fixed resolution (e.g. 224×224)
- Rescale pixel values to [0, 1]

Basic data augmentation applied on the training set:
- Horizontal flip
- Small rotations / shifts (optional based on implementation)

---

## 2. Model

Implemented using **TensorFlow / Keras**.

Core ideas:
- Convolution + MaxPooling layers to extract features
- Flatten / GlobalPooling before dense layers
- Dense layers with ReLU activation
- Final output layer with sigmoid activation for binary classification

Typical components:
- `Conv2D` + `MaxPooling2D`
- `Dropout` for regularization
- `BinaryCrossentropy` loss
- `Adam` optimizer
- Metrics: `accuracy`

---

## 3. Training

Key training details:
- Supervised training on labeled X‑ray images
- Trained on GPU
- Monitored training and validation accuracy/loss each epoch

Final training metrics:
- Training accuracy: **0.9085**
- Validation accuracy: **0.8750**

These indicate that the model generalizes reasonably well with limited overfitting.

---

## 4. Evaluation

Evaluated the final model on a held‑out test set.

Test classification report:

- NORMAL
  - Precision: **0.88**
  - Recall: **0.77**
  - F1‑score: **0.82**
  - Support: 234

- PNEUMONIA
  - Precision: **0.87**
  - Recall: **0.94**
  - F1‑score: **0.90**
  - Support: 390

Overall:
- Accuracy: **0.88** (624 images)
- Macro F1: **0.86**
- Weighted F1: **0.87**

The model is especially strong at detecting pneumonia (high recall), which is desirable in a medical screening context where missing positive cases is more critical than flagging some normal cases as pneumonia.

---

## 5. Files Overview

Typical structure (you can adapt to your repo):

- `notebooks/` – Jupyter notebooks for training and experiments
- `models/` – Saved model weights / architectures
- `src/` – Reusable training and data loading scripts
- `README.md` – Project description (this file)

---

## 6. Future Work

Possible extensions:
- Use transfer learning (VGG16, ResNet, EfficientNet, etc.)
- More advanced augmentations and regularization
- Class weighting or focal loss for imbalance
- Explainability (Grad‑CAM heatmaps on X‑rays)

---

## 7. Disclaimer

This project is for **learning and demonstration** only.
It is **not** a medical device and **must not** be used for real‑world diagnosis or treatment decisions.
