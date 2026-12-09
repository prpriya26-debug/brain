# Brain Tumor MRI Classification

A deep learning project that classifies brain MRI scans into 4 tumor categories using a **custom CNN** and **Transfer Learning (MobileNetV2)**, built with TensorFlow/Keras and deployed via a Streamlit web application.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Data Augmentation](#data-augmentation)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
- [Recorded Training Results](#recorded-training-results)
- [Notes](#notes)

---

## Overview

This project implements an end-to-end brain tumor MRI classification pipeline:

- **Custom CNN** — A convolutional network built from scratch with BatchNormalization and Dropout
- **Transfer Learning (MobileNetV2)** — Pre-trained on ImageNet, fine-tuned for tumor classification
- **Model Comparison** — Side-by-side evaluation of both models with metrics and charts
- **Streamlit Web App** — Interactive UI for real-time MRI upload and prediction

---

## Dataset

The dataset contains brain MRI scans organized into 4 classes across Training and Testing splits:

| Class | Description |
|-------|-------------|
| `glioma` | Glioma tumor |
| `meningioma` | Meningioma tumor |
| `notumor` | No tumor detected |
| `pituitary` | Pituitary tumor |

**Directory Structure:**

```
data/
    Training/
        glioma/
        meningioma/
        notumor/
        pituitary/
    Testing/
        glioma/
        meningioma/
        notumor/
        pituitary/
```

Dataset source: [Kaggle - Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

---

## Project Structure

```
Brain_tumor/
    data/                    MRI image dataset (Training and Testing)
    models/
        custom_cnn.h5        Trained Custom CNN model
        transfer_model.h5    Trained MobileNetV2 model (fine-tuned)
    train.py                 Training script (Custom CNN + Transfer Learning + Fine-Tuning)
    evaluate.py              Evaluation script (both models, metrics, confusion matrix)
    compare_models.py        Side-by-side model comparison with charts
    app.py                   Streamlit web application
    requirements.txt         Python dependencies
    .gitignore               Excludes local-only files
    .gitattributes           Git LFS rules for model checkpoints
    README.md
```

---

## Model Architecture

### Transfer Learning Model — MobileNetV2 (Recommended)

```
MobileNetV2 (ImageNet weights)
    Frozen base layers during initial training
    Top 30 layers unfrozen during fine-tuning
    --> GlobalAveragePooling2D
    --> Dense(256, relu)
    --> BatchNormalization
    --> Dropout(0.5)
    --> Dense(128, relu)
    --> Dropout(0.3)
    --> Dense(4, softmax)
```

- Input size: 224 x 224 x 3
- Optimizer: Adam (lr=0.001 initial, lr=1e-5 fine-tuning)
- Loss: Categorical Crossentropy

### Custom CNN (From Scratch)

```
Conv2D(32)  --> BatchNorm --> MaxPool
Conv2D(64)  --> BatchNorm --> MaxPool
Conv2D(128) --> BatchNorm --> MaxPool
Conv2D(256) --> BatchNorm --> MaxPool
    --> Flatten
    --> Dense(256, relu) --> BatchNorm --> Dropout(0.5)
    --> Dense(4, softmax)
```

---

## Data Augmentation

Applied to the training set to improve generalization:

| Augmentation       | Value         |
|--------------------|---------------|
| Rotation           | +/- 20 degrees |
| Width Shift        | 10%           |
| Height Shift       | 10%           |
| Zoom               | 10%           |
| Horizontal Flip    | Enabled       |
| Vertical Flip      | Enabled       |
| Brightness Range   | 0.8 to 1.2    |
| Pixel Normalization| 0 to 1 (rescale 1/255) |

---

## Setup and Installation

### Prerequisites

- Python 3.8 or higher
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Dependencies

| Package        | Purpose                          |
|----------------|----------------------------------|
| tensorflow     | Model building and training      |
| numpy          | Numerical operations             |
| matplotlib     | Accuracy and loss curve plots    |
| seaborn        | Confusion matrix visualization   |
| scikit-learn   | Evaluation metrics               |
| streamlit      | Web application interface        |
| pillow         | Image processing                 |

---

## Usage

Run all commands from the project root directory.

### 1. Train the Models

```bash
python train.py
```

Control which steps run using the flags at the top of `train.py`:

| Flag                  | Default | Description                                    |
|-----------------------|---------|------------------------------------------------|
| `SHOW_DATASET_OVERVIEW` | True | Display sample images, per-split class counts, class distribution, and source image resolutions |
| `RUN_PREPROCESSING`    | True  | Load and augment training data                 |
| `BUILD_MODEL`          | True  | Build and train the Custom CNN                 |
| `BUILD_TRANSFER_MODEL` | True  | Build and train MobileNetV2 transfer model     |
| `FINE_TUNE_TRANSFER`   | True  | Unfreeze top layers and fine-tune transfer model|

Training features:
- Full data augmentation pipeline
- 80/20 train/validation split
- EarlyStopping (patience=3) monitoring val_loss
- ModelCheckpoint saves the best model per run
- Live progress monitor prints epoch timestamps, accuracy, loss, elapsed time, and ETA

### 2. Evaluate Both Models

```bash
python evaluate.py
```

Output for each model:
- Test accuracy
- Classification report (precision, recall, F1-score per class)
- Confusion matrix heatmap
- Side-by-side comparison chart

### 3. Compare Models

```bash
python compare_models.py
```

Output:
- Per-class classification reports
- Side-by-side confusion matrices
- Grouped bar chart comparing accuracy, precision, recall, and F1-score
- Inference time per image and the fastest model on the current machine
- Final recommendation based on test accuracy, with weighted F1 and speed shown for context

### 4. Launch the Web Application

```bash
python -m streamlit run app.py
```

The app opens in a browser where you can:
- Select the model from the sidebar (Custom CNN or MobileNetV2)
- Upload a brain MRI image (JPG, JPEG, PNG)
- View the predicted tumor class and confidence score
- See probability bars for all 4 classes
- Read a description of the predicted tumor type

---

## Recorded Training Results

The figures below are training and validation accuracy recorded during one run; they are not test-set results. Run `python evaluate.py` or `python compare_models.py` to calculate performance on the held-out `data/Testing/` split.

### Training and Validation Accuracy

| Model                        | Training Accuracy | Validation Accuracy | Notes                        |
|------------------------------|:-----------------:|:-------------------:|------------------------------|
| Custom CNN                   | 86.06%            | 74.85%              | EarlyStopping at Epoch 7     |
| Transfer Learning (MobileNetV2) | 89.46%         | 79.76%              | Initial training stage       |
| Transfer + Fine-Tuning       | 90.11%            | 77.74%              | Fine-tuning stage; top 30 base-model layers trainable, Adam lr=1e-5 |

### Training Callbacks Used

- **EarlyStopping** — monitors `val_loss`, patience=3, restores best weights
- **ModelCheckpoint** — saves best model based on `val_accuracy`
- **TrainingMonitor** (custom) — prints live progress, timestamps, ETA per epoch

### Saved Models

| File                    | Size     | Description                     |
|-------------------------|----------|---------------------------------|
| `models/custom_cnn.h5`  | ~113 MiB | Best custom CNN checkpoint          |
| `models/transfer_model.h5` | ~25 MiB | MobileNetV2 checkpoint; the same file is used for initial training and fine-tuning |

---

## Notes

- Run all commands from the project root directory (`Brain_tumor/`)
- Ensure `data/Training/` and `data/Testing/` exist before running `train.py`, `evaluate.py`, or `compare_models.py`
- The `models/` directory is created automatically during training
- The Streamlit app only requires the `models/` folder — no dataset needed to run predictions
- When sharing the project, include the `models/` folder to avoid retraining
- Close matplotlib graph windows when they appear to allow the script to continue

### GitHub files

- Large model checkpoints use Git LFS; MRI images remain regular Git files.
- `brain_tumour.txt` and generated Python cache files are excluded from version control.
