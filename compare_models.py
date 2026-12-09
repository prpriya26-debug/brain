"""
compare_models.py
─────────────────
Standalone model comparison script for the Brain Tumor MRI Classification project.

Loads both the custom CNN and the MobileNetV2 transfer learning model,
evaluates them on the test set, and produces:
  1. A per-class metrics table for each model
  2. A grouped bar chart comparing accuracy and class-balanced quality metrics
  3. Side-by-side confusion matrices
  4. Accuracy, reliability, and efficiency leaders with a transparent recommendation

Usage:
    python compare_models.py
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
MODELS = {
    'Custom CNN':              os.path.join('models', 'custom_cnn.h5'),
    'Transfer (MobileNetV2)': os.path.join('models', 'transfer_model.h5'),
}

TEST_DIR   = os.path.join('data', 'Testing')
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
# ──────────────────────────────────────────────────────────────


def get_predictions(model_path, test_dir, img_size, batch_size):
    """
    Load a model and run predictions on the test set.

    Returns:
        tuple: (true_classes, predicted_classes, class_names, predictions_proba,
                inference_seconds, model_size_mb)
               Returns six None values if the model file is missing or cannot be loaded.
    """
    if not os.path.exists(model_path):
        print(f"  ⚠️  Model not found: {model_path}")
        return None, None, None, None, None, None

    print(f"  Loading model: {model_path}")
    try:
        model = load_model(model_path)
    except Exception as e:
        print(f"  ❌ Failed to load model: {e}")
        return None, None, None, None, None, None

    test_datagen = ImageDataGenerator(rescale=1./255)
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False   # MUST be False so indices align with true_classes
    )

    class_names = list(test_gen.class_indices.keys())
    print(f"  Running predictions on {test_gen.samples} images...")
    # Warm up graph tracing before timing, then reset so every model sees the same test images.
    test_gen.reset()
    model.predict(test_gen, steps=1, verbose=0)
    test_gen.reset()
    started_at = time.perf_counter()
    proba             = model.predict(test_gen, verbose=1)
    inference_seconds = time.perf_counter() - started_at
    predicted_classes = np.argmax(proba, axis=1)
    true_classes      = test_gen.classes

    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    return (true_classes, predicted_classes, class_names, proba,
            inference_seconds, model_size_mb)


def compute_metrics(true_classes, predicted_classes, class_names,
                    inference_seconds, sample_count, model_size_mb):
    """Compute test quality, class-balanced reliability, and deployment efficiency metrics."""
    labels = list(range(len(class_names)))
    report = classification_report(
        true_classes, predicted_classes,
        labels=labels, target_names=class_names,
        output_dict=True, zero_division=0
    )
    per_class_recalls = [report[name]['recall'] for name in class_names]
    return {
        'accuracy':  accuracy_score(true_classes, predicted_classes),
        'precision': precision_score(true_classes, predicted_classes, average='weighted', zero_division=0),
        'recall':    recall_score(true_classes, predicted_classes, average='weighted', zero_division=0),
        'f1':        f1_score(true_classes, predicted_classes, average='weighted', zero_division=0),
        'macro_f1': report['macro avg']['f1-score'],
        'min_class_recall': min(per_class_recalls, default=0.0),
        'inference_ms_per_image': inference_seconds * 1000 / max(sample_count, 1),
        'model_size_mb': model_size_mb,
        'report':    classification_report(
            true_classes, predicted_classes,
            labels=labels, target_names=class_names, zero_division=0
        ),
        'report_dict': report,
        'cm':        confusion_matrix(true_classes, predicted_classes, labels=labels),
        'class_names': class_names,
    }


def plot_side_by_side_cm(results):
    """Plot confusion matrices for all models side by side."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(9 * n, 7))
    if n == 1:
        axes = [axes]

    cmap = sns.color_palette("Blues", as_cmap=True)
    for ax, (label, metrics) in zip(axes, results.items()):
        sns.heatmap(
            metrics['cm'], annot=True, fmt='d', cmap=cmap,
            xticklabels=metrics['class_names'],
            yticklabels=metrics['class_names'],
            ax=ax
        )
        ax.set_title(f'{label}\nAccuracy: {metrics["accuracy"]*100:.2f}%',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

    plt.suptitle('Confusion Matrix Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


def plot_metrics_comparison(results):
    """Plot grouped bar chart comparing key metrics across all models."""
    metric_keys   = ['accuracy', 'precision', 'recall', 'f1', 'macro_f1', 'min_class_recall']
    metric_labels = ['Accuracy', 'Weighted precision', 'Weighted recall',
                     'Weighted F1', 'Macro F1', 'Worst-class recall']
    model_names   = list(results.keys())
    colors        = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

    x         = np.arange(len(metric_keys))
    bar_width = 0.8 / len(model_names)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (name, metrics) in enumerate(results.items()):
        values = [metrics[k] for k in metric_keys]
        offset = (i - len(model_names) / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, values, bar_width,
                      label=name, color=colors[i % len(colors)], alpha=0.87)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8, fontweight='bold')

    ax.set_title('Model Comparison — Key Metrics', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Score', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()


def print_summary_table(results):
    """Print quality/efficiency metrics and explain the model leaders by criterion."""
    print("\n" + "=" * 75)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 75)
    header = (f"  {'Model':<30} {'Accuracy':>9} {'W-Prec':>8} {'W-Recall':>9}"
              f" {'W-F1':>8} {'Macro-F1':>9} {'Min-Recall':>11}"
              f" {'ms/image':>10} {'Size MB':>9}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for name, metrics in results.items():
        print(f"  {name:<30}"
              f" {metrics['accuracy']*100:>8.2f}%"
              f" {metrics['precision']:>8.4f}"
              f" {metrics['recall']:>9.4f}"
              f" {metrics['f1']:>8.4f}"
              f" {metrics['macro_f1']:>9.4f}"
              f" {metrics['min_class_recall']:>10.4f}"
              f" {metrics['inference_ms_per_image']:>10.2f}"
              f" {metrics['model_size_mb']:>9.2f}")

    best_accuracy = max(results.items(), key=lambda item: item[1]['accuracy'])
    fastest = min(results.items(), key=lambda item: item[1]['inference_ms_per_image'])
    most_reliable = max(
        results.items(),
        key=lambda item: (item[1]['macro_f1'], item[1]['min_class_recall'], item[1]['accuracy'])
    )

    print("\nMetric leaders:")
    print(f"  Most accurate: {best_accuracy[0]} ({best_accuracy[1]['accuracy']*100:.2f}% test accuracy)")
    print(f"  Fastest: {fastest[0]} ({fastest[1]['inference_ms_per_image']:.2f} ms/image; "
          f"{fastest[1]['model_size_mb']:.2f} MB on disk)")
    print(f"  Most reliable by class-balanced test performance: {most_reliable[0]} "
          f"(macro F1 {most_reliable[1]['macro_f1']:.4f}; "
          f"worst-class recall {most_reliable[1]['min_class_recall']:.4f})")
    print("\nDeployment recommendation:")
    print(f"  Use {most_reliable[0]} as the quality-first candidate because it leads on macro F1 "
          "(tie-breakers: worst-class recall, then accuracy). Compare its latency and file size "
          "above against the fastest model before choosing a deployment target.")
    print(f"  Candidate model file: {MODELS[most_reliable[0]]}")


def print_per_class_report(results):
    """Print detailed per-class classification report for each model."""
    for name, metrics in results.items():
        print(f"\n--- Per-Class Report: {name} ---")
        print(metrics['report'])


def main():
    if not os.path.exists(TEST_DIR):
        print(f"Error: Test directory '{TEST_DIR}' not found.")
        print("Please ensure data/Testing/ exists with class subfolders.")
        return

    print("\n🔍 Brain Tumor MRI — Model Comparison")
    print("=" * 60)

    results = {}

    for label, model_path in MODELS.items():
        print(f"\n[{label}]")
        (true_y, pred_y, class_names, _, inference_seconds,
         model_size_mb) = get_predictions(
            model_path, TEST_DIR, IMG_SIZE, BATCH_SIZE
        )

        if true_y is None:
            print(f"  Skipped: {label}")
            continue

        metrics = compute_metrics(true_y, pred_y, class_names,
                                  inference_seconds, len(true_y), model_size_mb)
        results[label] = metrics
        print(f"  ✅ Accuracy: {metrics['accuracy']*100:.2f}% | "
              f"macro F1: {metrics['macro_f1']:.4f} | "
              f"worst-class recall: {metrics['min_class_recall']:.4f} | "
              f"inference: {metrics['inference_ms_per_image']:.2f} ms/image")

    if not results:
        print("\n❌ No models could be evaluated. Please train models first (python train.py).")
        return

    # ── Per-class reports ──
    print_per_class_report(results)

    # ── Side-by-side confusion matrices ──
    plot_side_by_side_cm(results)

    # ── Grouped bar chart comparison ──
    plot_metrics_comparison(results)

    # ── Full metrics and criterion-based recommendation ──
    print_summary_table(results)


if __name__ == "__main__":
    main()
