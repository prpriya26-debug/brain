import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Models to evaluate — add or remove paths as needed
MODELS_TO_EVALUATE = {
    'Custom CNN':           os.path.join('models', 'custom_cnn.h5'),
    'Transfer (MobileNetV2)': os.path.join('models', 'transfer_model.h5'),
}


def evaluate_model(model_label, model_path, test_dir, img_size=(224, 224), batch_size=32):
    """
    Evaluate a single saved model on the test set.

    Args:
        model_label  (str): Human-readable name of the model.
        model_path   (str): Path to the saved .h5 model file.
        test_dir     (str): Path to the test directory.
        img_size    (tuple): Target image dimensions (H, W).
        batch_size   (int): Batch size for inference.

    Returns:
        dict: Metrics dict containing accuracy, classification report, and confusion matrix.
              Returns None if model or test dir is missing.
    """
    print(f"\n{'='*60}")
    print(f"  Evaluating: {model_label}")
    print(f"  Model Path: {model_path}")
    print(f"{'='*60}")

    # --- Validate paths ---
    if not os.path.exists(model_path):
        print(f"  ⚠️  Model file not found: '{model_path}'. Skipping.")
        return None

    if not os.path.exists(test_dir):
        print(f"  ⚠️  Test directory not found: '{test_dir}'. Skipping.")
        return None

    # --- Load model ---
    print("  Loading model...")
    try:
        model = load_model(model_path)
        print("  ✅ Model loaded successfully.")
    except Exception as e:
        print(f"  ❌ Error loading model: {e}")
        return None

    # --- Prepare test data ---
    print("  Preparing test data generator...")
    test_datagen = ImageDataGenerator(rescale=1./255)

    # shuffle=False is CRITICAL — predictions must align with true labels
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    class_names = list(test_generator.class_indices.keys())
    print(f"  Classes detected: {class_names}")

    # --- Run predictions ---
    print("  Running predictions...")
    predictions     = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes      = test_generator.classes

    # --- Calculate metrics ---
    accuracy  = accuracy_score(true_classes, predicted_classes)
    report    = classification_report(
        true_classes, predicted_classes,
        target_names=class_names, output_dict=True
    )
    cm = confusion_matrix(true_classes, predicted_classes)

    # --- Print results ---
    print(f"\n  --- Evaluation Results: {model_label} ---")
    print(f"  Test Accuracy : {accuracy * 100:.2f}%")
    print(f"\n  Classification Report:")
    print(classification_report(true_classes, predicted_classes, target_names=class_names))

    # --- Confusion Matrix heatmap ---
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title(f'Confusion Matrix — {model_label}', fontsize=13, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

    return {
        'label':         model_label,
        'accuracy':      accuracy,
        'report':        report,
        'confusion_matrix': cm,
        'class_names':   class_names
    }


def plot_comparison(results):
    """
    Plot a grouped bar chart comparing key metrics across all evaluated models.

    Args:
        results (list[dict]): List of result dicts returned by evaluate_model().
    """
    valid_results = [r for r in results if r is not None]
    if len(valid_results) < 2:
        print("\nℹ️  Need at least 2 models to generate a comparison chart.")
        return

    metrics    = ['precision', 'recall', 'f1-score']
    model_names = [r['label'] for r in valid_results]
    x           = np.arange(len(metrics))
    bar_width   = 0.35
    colors      = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Chart 1: Weighted avg precision / recall / F1 ──
    ax1 = axes[0]
    for i, result in enumerate(valid_results):
        weighted = result['report']['weighted avg']
        values   = [weighted[m] for m in metrics]
        ax1.bar(x + i * bar_width, values, bar_width,
                label=result['label'], color=colors[i % len(colors)])

    ax1.set_title('Weighted Avg — Precision / Recall / F1', fontweight='bold')
    ax1.set_xticks(x + bar_width / 2)
    ax1.set_xticklabels([m.capitalize() for m in metrics])
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel('Score')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    for container in ax1.containers:
        ax1.bar_label(container, fmt='%.3f', padding=2, fontsize=8)

    # ── Chart 2: Overall Accuracy ──
    ax2 = axes[1]
    acc_values = [r['accuracy'] for r in valid_results]
    bars = ax2.bar(model_names, acc_values, color=colors[:len(valid_results)], width=0.4)
    ax2.set_title('Overall Test Accuracy', fontweight='bold')
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel('Accuracy')
    ax2.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, acc_values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{val*100:.2f}%', ha='center', va='bottom', fontweight='bold')

    plt.suptitle('Model Comparison — Custom CNN vs Transfer Learning', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # ── Print summary table ──
    print("\n--- Model Comparison Summary ---")
    header = f"{'Model':<30} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}"
    print(header)
    print('-' * len(header))
    for r in valid_results:
        w = r['report']['weighted avg']
        print(f"{r['label']:<30} {r['accuracy']*100:>9.2f}%"
              f" {w['precision']:>10.4f} {w['recall']:>10.4f} {w['f1-score']:>10.4f}")

    # ── Recommend best model ──
    best = max(valid_results, key=lambda r: r['accuracy'])
    print(f"\n🏆 Best model for deployment: {best['label']}"
          f" (Accuracy: {best['accuracy']*100:.2f}%)")


if __name__ == "__main__":
    TEST_DIR   = os.path.join('data', 'Testing')
    IMG_SIZE   = (224, 224)
    BATCH_SIZE = 32

    all_results = []

    # Evaluate every model listed in MODELS_TO_EVALUATE
    for label, path in MODELS_TO_EVALUATE.items():
        result = evaluate_model(
            model_label=label,
            model_path=path,
            test_dir=TEST_DIR,
            img_size=IMG_SIZE,
            batch_size=BATCH_SIZE
        )
        all_results.append(result)

    # Compare all evaluated models
    plot_comparison(all_results)
