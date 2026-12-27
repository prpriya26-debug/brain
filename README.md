# Brain Tumor MRI Image Classification

Can a small convolutional network trained from scratch match a pretrained model on brain MRI images? This project compares a **custom CNN** with **MobileNetV2** on four labels — glioma, meningioma, no tumor and pituitary tumor. Both trained models are included, so you can try them in Streamlit without training them first.

**MobileNetV2 classified 1,099 of 1,280 test images correctly (85.86%).** The custom CNN classified 1,076 correctly (84.06%) and processed images faster in the batch evaluation. Meningioma was the hardest class for both models.

> **Educational use only.** The app displays model predictions. A high score does not confirm a diagnosis, and a “no tumor” prediction cannot rule out disease.

[Run the app](#run-the-app) · [Compare results](#test-results) · [Explore the data](#dataset-and-preprocessing) · [Reproduce the evaluation](#reproduce-the-evaluation)

![One MRI example from each of the four training categories](results/samples.png)

## Run the app

Use Python 3.13. Open PowerShell in the project folder containing `app.py` and run these commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

1. Open the local URL printed by Streamlit. The sidebar defaults to MobileNetV2.
2. Upload a JPG, JPEG or PNG image of up to 16 megapixels. For a quick demo, choose a file from `data/Testing/`.
3. Review the preview, predicted label, confidence and scores for all four classes. Switch models in the sidebar to compare predictions on the same image.

The app flags a top score below 50% as low confidence. This threshold is a display rule. The scores have not been calibrated as clinical probabilities.

Keep each `.h5` file beside its matching `.json` file in `models/`. The JSON records the class order and training details. The app reads its default model from [selection.json](results/selection.json). It can run without the dataset or image cache.

## Test results

Both exported models were evaluated on the same 1,280 images. Weighted scores account for the number of examples in each class. Macro F1 gives each class equal weight.

| Model | Correct | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 1,076 | 84.06% | 83.86% | 84.06% | 83.55% | 83.31% |
| MobileNetV2 | 1,099 | **85.86%** | **85.62%** | **85.86%** | **85.56%** | **85.10%** |

### Which model should I use?

- **MobileNetV2** is the default because its validation macro F1 was 94.65%, compared with 93.14% for the CNN. Selection happens before test evaluation. Ties are resolved by the lowest class recall, then accuracy.
- **Custom CNN** uses a smaller checkpoint (1.63 MiB versus 9.61 MiB) and averaged 2.04 ms per image versus 23.02 ms for MobileNetV2. These measurements include reading cached batches of up to 32 images after warm-up. Single-upload response time will vary by machine.

### Which classes were most often missed?

Recall measures the fraction of images in each category that the model classified correctly.

| Actual class | Test images | CNN recall | MobileNetV2 recall |
|---|---:|---:|---:|
| Glioma | 299 | **82.27%** | 81.61% |
| Meningioma | 300 | 61.00% | **67.33%** |
| No tumor | 381 | 92.39% | **95.54%** |
| Pituitary tumor | 300 | **98.33%** | 96.33% |

MobileNetV2 missed 98 of 300 meningioma images. It labeled 43 as no tumor, 38 as pituitary tumor and 17 as glioma. The CNN missed 117 meningioma images, including 74 labeled no tumor.

In the confusion matrices, rows are dataset labels and columns are predictions. The diagonal counts correct predictions.

| Custom CNN | MobileNetV2 |
|:---:|:---:|
| ![CNN confusion matrix](results/custom_cnn_matrix.png) | ![MobileNetV2 confusion matrix](results/transfer_model_matrix.png) |

[Full per-class metrics](results/test.json) · [Model comparison](results/comparison.md)

## Dataset and preprocessing

The supplied **Tumour(updated)** dataset is attributed to the [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). The 7,022 source images span 382 resolutions in the training folder and 193 in the testing folder.

![Image counts by category in the original Training and Testing folders](results/distribution.png)

The first two columns of counts describe the original folders. The last three show the images used after duplicate removal.

| Category | Original training | Original testing | Fitting | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Glioma | 1,321 | 300 | 1,056 | 265 | 299 |
| Meningioma | 1,339 | 305 | 984 | 246 | 300 |
| No tumor | 1,595 | 405 | 1,060 | 265 | 381 |
| Pituitary tumor | 1,457 | 300 | 1,152 | 288 | 300 |
| **Total** | **5,712** | **1,310** | **4,252** | **1,064** | **1,280** |

1. **Prepare images.** [The shared pipeline](pipeline.py) converts each image to RGB, resizes it to 224 × 224 using nearest-neighbor sampling and scales pixels to the range 0–1.
2. **Remove repeats.** [The preparation script](prepare.py) keeps one copy of each resized image, prioritizing the original testing folder. It excludes 426 files without deleting the originals. It checks for identical pixels at both source and input resolutions.
3. **Split by class.** The script reserves 20% of the remaining training images for validation using stratified sampling and seed 4207. [The split manifest](split_v1.csv) records each file's assignment.
4. **Augment fitting images only.** Each model sees the original and one augmented view of every fitting image, yielding 8,504 examples. Transformations include rotation, horizontal and vertical flips, shifts, zoom and brightness changes.

**Evaluation limits.** The dataset lacks patient identifiers, so different slices from one patient may appear in more than one split. The original test folder was also inspected during an earlier project review. The scores describe this dataset and do not establish performance on patients from other sources.

## Model design and training

Both models accept 224 × 224 RGB inputs and return four softmax scores. TensorFlow and Keras handle training, scikit-learn computes classification metrics, Matplotlib generates plots and Streamlit serves the interface. See [requirements.txt](requirements.txt) for pinned versions.

| Component | Custom CNN | MobileNetV2 |
|---|---|---|
| Feature extraction | Internal resize to 64 × 64, then three convolution blocks with 16, 32 and 64 filters | Frozen ImageNet backbone with the original classifier removed |
| Processing | Batch normalization, ReLU and max pooling in each block | Internal scaling to −1 through 1 and global average pooling |
| Classifier | Flatten, 96-unit dense layer, 40% dropout | Batch normalization, 30% dropout, 128-unit dense layer, 35% dropout |
| Training budget | Up to 12 epochs | Up to 18 epochs |

Both use Adam with a learning rate of 0.001, sparse categorical cross-entropy and batches of 48. Each model has its own checkpoint. Training stops after three epochs without a reduction in validation loss. The script reloads the minimum-loss checkpoint before exporting each complete model.

### Training history

The accuracy and loss columns below refer to the selected epoch. MobileNetV2 ran for eight epochs and kept the weights from epoch five.

| Model | Epochs run | Selected epoch | Training accuracy | Validation accuracy | Validation loss |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 12 | 12 | 88.35% | 93.33% | 0.1919 |
| MobileNetV2 | 8 | 5 | 93.03% | 94.74% | 0.1446 |

![Custom CNN training and validation accuracy and loss over 12 epochs](results/custom_cnn.png)

![MobileNetV2 training and validation accuracy and loss over 8 epochs](results/transfer_model.png)

[CNN training log](results/custom_cnn.csv) · [MobileNetV2 training log](results/transfer_model.csv)

## Reproduce the evaluation

After installing the dependencies, run these commands in the project root. The first command rebuilds the local image cache and split manifest from `data/`. Allow about 1.1 GB for the cache. Evaluation checks that the manifest matches the one recorded for each checkpoint.

```powershell
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe compare_models.py
```

### Retrain both classifiers

To repeat the experiment, run the commands below **after preparation**. Training replaces the supplied checkpoints and histories, so keep a copy if you want to preserve the original results. The first MobileNetV2 run needs internet access if the ImageNet weights are not already cached.

```powershell
.\.venv\Scripts\python.exe explore.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe compare_models.py
```

## Project structure

```text
data/                 Original Training and Testing folders
models/               Trained H5 models and matching JSON metadata
results/              Metrics, histories, plots and model selection
split_v1.csv          Image assignments and duplicate checks
pipeline.py           Shared image handling, labels and inference
prepare.py            Dataset split and image cache
explore.py            Sample images and class distribution
train.py              Model construction, training and export
evaluate.py           Validation selection, test metrics and matrices
compare_models.py     Performance and efficiency comparison
app.py                Streamlit interface
requirements.txt      Python dependencies
```
