import os
import time
import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, GlobalAveragePooling2D, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback
from tensorflow.keras.applications import MobileNetV2

# --- CONTROL FLAGS for Academic Demonstration ---
# Toggle these flags to demonstrate different phases of the project independently.
SHOW_DATASET_OVERVIEW  = True    # Step 1: Dataset understanding and verification
RUN_PREPROCESSING      = True    # Step 2: Data preprocessing and generator creation (Required for training)
BUILD_MODEL            = True    # Step 3: Define and train the Custom CNN
BUILD_TRANSFER_MODEL   = True    # Step 4: Define and train the Transfer Learning model
FINE_TUNE_TRANSFER     = True    # Step 5: Unfreeze top layers and fine-tune transfer model


# ──────────────────────────────────────────────────────────────
# Custom Training Monitor Callback
# ──────────────────────────────────────────────────────────────
class TrainingMonitor(Callback):
    """
    Custom Keras callback that prints:
    - Timestamp at the start and end of each epoch
    - Elapsed time since training began
    - Estimated time remaining (ETA)
    - A clear ASCII progress bar
    - A heartbeat every 30 seconds within an epoch so you know it's not frozen
    """

    def __init__(self, total_epochs, model_name='model'):
        super().__init__()
        self.total_epochs  = total_epochs
        self.model_name    = model_name
        self.session_start = None
        self.epoch_start   = None
        self.epoch_times   = []

    def on_train_begin(self, logs=None):
        self.session_start = time.time()
        print()
        print('=' * 65)
        print(f'  Training Started : {self.model_name}')
        print(f'  Started at       : {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        print(f'  Total Epochs     : {self.total_epochs}')
        print('=' * 65)

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.time()
        now = datetime.datetime.now().strftime('%H:%M:%S')
        bar = self._progress_bar(epoch, self.total_epochs)
        print(f'\n  {bar}')
        print(f'  Epoch {epoch + 1}/{self.total_epochs} started at {now}')

    def on_epoch_end(self, epoch, logs=None):
        elapsed_epoch   = time.time() - self.epoch_start
        elapsed_total   = time.time() - self.session_start
        self.epoch_times.append(elapsed_epoch)

        avg_epoch_time  = sum(self.epoch_times) / len(self.epoch_times)
        epochs_left     = self.total_epochs - (epoch + 1)
        eta_seconds     = avg_epoch_time * epochs_left
        eta_str         = str(datetime.timedelta(seconds=int(eta_seconds)))
        elapsed_str     = str(datetime.timedelta(seconds=int(elapsed_total)))

        logs = logs or {}
        train_acc = logs.get('accuracy', 0)
        val_acc   = logs.get('val_accuracy', 0)
        train_loss= logs.get('loss', 0)
        val_loss  = logs.get('val_loss', 0)

        print(f'  Epoch {epoch + 1} complete  ({elapsed_epoch:.0f}s)')
        print(f'    Train : accuracy = {train_acc*100:.2f}%  |  loss = {train_loss:.4f}')
        print(f'    Val   : accuracy = {val_acc*100:.2f}%  |  loss = {val_loss:.4f}')
        print(f'    Elapsed: {elapsed_str}  |  ETA: {eta_str}')

        # Best model checkpoint notification
        if logs.get('val_accuracy', 0) == max(logs.get('val_accuracy', 0), 0):
            pass  # checkpoint callback handles printing

    def on_train_end(self, logs=None):
        total_time = time.time() - self.session_start
        total_str  = str(datetime.timedelta(seconds=int(total_time)))
        print()
        print('=' * 65)
        print(f'  Training Complete : {self.model_name}')
        print(f'  Total time        : {total_str}')
        print(f'  Finished at       : {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        print('=' * 65)

    @staticmethod
    def _progress_bar(current_epoch, total_epochs, width=40):
        """Return a plain ASCII progress bar string."""
        filled = int(width * current_epoch / total_epochs)
        bar    = '#' * filled + '-' * (width - filled)
        pct    = 100 * current_epoch / total_epochs
        return f'[{bar}] {pct:.0f}%  (Epoch {current_epoch + 1} of {total_epochs})'


def explore_dataset():
    """
    Step 1 Logic:
    - Detect class names
    - Count images per class (class imbalance check)
    - Display sample MRI images using matplotlib
    - Plot class distribution bar chart
    """
    train_dir = os.path.join('data', 'Training')
    test_dir = os.path.join('data', 'Testing')

    if not os.path.isdir(train_dir):
        print(f"Error: Directory '{train_dir}' not found.")
        return

    classes = sorted(d for d in os.listdir(train_dir)
                     if os.path.isdir(os.path.join(train_dir, d)))

    if not classes:
        print("No class folders found in data/Training.")
        return

    print(f"Detected Classes ({len(classes)}): {classes}")

    split_counts = {'Training': {}, 'Testing': {}}
    dimensions = {'Training': {}, 'Testing': {}}
    n_classes = len(classes)
    fig, axes = plt.subplots(1, n_classes, figsize=(15, 5))
    if n_classes == 1:
        axes = [axes]

    for i, class_name in enumerate(classes):
        class_dir = os.path.join(train_dir, class_name)
        images = sorted(f for f in os.listdir(class_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg')))
        split_counts['Training'][class_name] = len(images)
        test_class_dir = os.path.join(test_dir, class_name)
        split_counts['Testing'][class_name] = (
            sum(f.lower().endswith(('.png', '.jpg', '.jpeg'))
                for f in os.listdir(test_class_dir))
            if os.path.isdir(test_class_dir) else 0
        )
        print(f"  {class_name:<15} | Training: {split_counts['Training'][class_name]:>5}"
              f" | Testing: {split_counts['Testing'][class_name]:>5}")

        if images:
            sample_image = images[0]
            image_path = os.path.join(class_dir, sample_image)
            img = mpimg.imread(image_path)
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(f"{class_name}\n{len(images)} images")
            axes[i].axis('off')

        # Inspect every image in both splits so source resolution differences are visible.
        for split, split_dir in (('Training', class_dir), ('Testing', test_class_dir)):
            if not os.path.isdir(split_dir):
                continue
            split_images = [f for f in os.listdir(split_dir)
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            for filename in split_images:
                image_path = os.path.join(split_dir, filename)
                try:
                    with Image.open(image_path) as source_image:
                        size = source_image.size
                    dimensions[split][size] = dimensions[split].get(size, 0) + 1
                except (OSError, ValueError) as exc:
                    print(f"  Could not inspect {image_path}: {exc}")

    for split, size_counts in dimensions.items():
        print(f"\n{split} image resolutions (width x height):")
        for size, count in sorted(size_counts.items(), key=lambda item: (-item[1], item[0])):
            print(f"  {size[0]} x {size[1]}: {count}")
    print("  Source resolutions are normalized to 224 x 224 by the image generators.")

    plt.suptitle("Sample MRI Images per Class", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # --- Class Distribution Bar Chart (imbalance check) ---
    plt.figure(figsize=(8, 5))
    positions = np.arange(n_classes)
    width = 0.38
    plt.bar(positions - width / 2,
            [split_counts['Training'][name] for name in classes], width,
            label='Training', color='#4C72B0')
    plt.bar(positions + width / 2,
            [split_counts['Testing'][name] for name in classes], width,
            label='Testing', color='#DD8452')
    plt.xticks(positions, classes)
    plt.title('Class Distribution by Split', fontsize=14, fontweight='bold')
    plt.xlabel('Tumor Class')
    plt.ylabel('Number of Images')
    plt.legend()
    plt.tight_layout()
    plt.show()


def setup_generators():
    """
    Step 2 Logic:
    - Initialize ImageDataGenerator with rescaling, augmentation, and validation split
    - Augmentations applied: rotation, horizontal flip, vertical flip,
      zoom, brightness adjustments, and shifts
    - Create train and validation generators
    """
    DATA_DIR   = os.path.join('data', 'Training')
    IMG_SIZE   = (224, 224)
    BATCH_SIZE = 32

    if not os.path.exists(DATA_DIR):
        print(f"Error: Directory '{DATA_DIR}' not found.")
        return None, None

    # Training Generator — with full augmentation suite
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,           # ✅ Added: vertical flip
        brightness_range=[0.8, 1.2]   # ✅ Added: brightness augmentation
    )

    # Validation Generator — no augmentation, only rescaling
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    print("Data augmentation enabled for training set:")
    print("  - Rotation (±20°)")
    print("  - Width/Height Shifts (10%)")
    print("  - Zoom (10%)")
    print("  - Horizontal & Vertical Flip")
    print("  - Brightness Adjustment (0.8 – 1.2)")

    print("\nTraining Data:")
    train_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    print("\nValidation Data:")
    val_generator = val_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    return train_generator, val_generator


def build_cnn_model(input_shape=(224, 224, 3), num_classes=4):
    """
    Step 3 Logic:
    - Define CNN architecture using Sequential API
    - Conv → BatchNorm → MaxPool blocks (avoids overfitting, stabilizes learning)
    - Dropout before final Dense layer
    - Compile the model
    """
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),      # ✅ Added: stabilizes activations
        MaxPooling2D((2, 2)),

        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),      # ✅ Added
        MaxPooling2D((2, 2)),

        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),      # ✅ Added
        MaxPooling2D((2, 2)),

        # Block 4 — deeper feature extraction
        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # Flatten and Dense
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),

        # Output Layer
        Dense(num_classes, activation='softmax')
    ], name='Custom_CNN')

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def build_transfer_model(input_shape=(224, 224, 3), num_classes=4):
    """
    Step 4 Logic:
    - Load MobileNetV2 with ImageNet weights, exclude top layers
    - Freeze base layers for initial training
    - Add custom classification head suited for the tumor categories
    """
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False  # Freeze for initial training

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ], name='Transfer_MobileNetV2')

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def fine_tune_model(model, train_generator, val_generator, epochs=5, model_name='transfer_model.h5'):
    """
    Step 5 Logic — Fine-Tuning:
    - Unfreeze the top N layers of the base MobileNetV2 model
    - Recompile with a much lower learning rate to avoid destroying learned weights
    - Train for a few more epochs to squeeze out extra accuracy
    """
    # The base model is the first layer in our Sequential model
    base_model = model.layers[0]

    # Unfreeze the top 30 layers of the base model
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30

    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    trainable_count = sum(1 for l in base_model.layers if l.trainable)
    print(f"\nFine-tuning: {trainable_count} layers unfrozen in base model (top 30 layers).")

    # Recompile with a very low learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )

    checkpoint = ModelCheckpoint(
        filepath=os.path.join('models', model_name),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    monitor = TrainingMonitor(total_epochs=epochs, model_name=model_name + ' [Fine-Tune]')

    print(f"\nStarting Fine-Tuning (Epochs: {epochs} | LR: 1e-5)...")
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[early_stopping, checkpoint, monitor],
        verbose=0   # Suppress Keras default output — TrainingMonitor handles display
    )

    print("\nFine-Tuning Complete.")
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"Post Fine-Tune Validation Accuracy: {final_val_acc*100:.2f}%")
    _plot_history(history, title_prefix=model_name.replace('.h5', '') + ' Fine-Tuned')

    return history


def train_network(model, train_generator, val_generator, epochs=15, model_name='custom_cnn.h5'):
    """
    Model Training Logic:
    - Define Callbacks (EarlyStopping, ModelCheckpoint)
    - Train the model using .fit()
    - Plot Accuracy and Loss curves
    """
    if not os.path.exists('models'):
        os.makedirs('models')

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )

    checkpoint = ModelCheckpoint(
        filepath=os.path.join('models', model_name),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    monitor = TrainingMonitor(total_epochs=epochs, model_name=model_name)

    print(f"\nStarting Training (Epochs: {epochs} | Model: {model_name})...")
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=[early_stopping, checkpoint, monitor],
        verbose=0   # Suppress Keras default output — TrainingMonitor handles display
    )

    print("\nTraining Complete.")
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc   = history.history['val_accuracy'][-1]
    print(f"Final Training Accuracy   : {final_train_acc*100:.2f}%")
    print(f"Final Validation Accuracy : {final_val_acc*100:.2f}%")

    _plot_history(history, title_prefix=model_name.replace('.h5', ''))

    return history


def _plot_history(history, title_prefix='Model'):
    """Helper: Plot training & validation accuracy and loss curves."""
    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'],     label='Train Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Val Accuracy',   linewidth=2)
    plt.title(f'{title_prefix} — Accuracy', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'],     label='Train Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Val Loss',   linewidth=2)
    plt.title(f'{title_prefix} — Loss', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    IMG_SHAPE   = (224, 224, 3)
    NUM_CLASSES = 4

    # --- STEP 1: Dataset Overview ---
    if SHOW_DATASET_OVERVIEW:
        print("\n--- STEP 1: DATASET OVERVIEW ---")
        explore_dataset()

    # --- STEP 2: Preprocessing & Generators ---
    train_gen, val_gen = None, None
    if RUN_PREPROCESSING:
        print("\n--- STEP 2: PREPROCESSING ---")
        train_gen, val_gen = setup_generators()

        if train_gen and val_gen:
            images, labels = next(train_gen)
            print("\n--- Data Generator Verification ---")
            print(f"  Batch Image Shape : {images.shape}")
            print(f"  Batch Label Shape : {labels.shape}")
            print(f"  Number of Classes : {len(train_gen.class_indices)}")
            print(f"  Class Indices     : {train_gen.class_indices}")

    if train_gen is None or val_gen is None:
        print("Error: Generators not available. Enable RUN_PREPROCESSING.")
        exit(1)

    # --- STEP 3: Custom CNN — Build & Train ---
    if BUILD_MODEL:
        print("\n--- STEP 3: BUILD & TRAIN CUSTOM CNN ---")
        cnn_model = build_cnn_model(input_shape=IMG_SHAPE, num_classes=NUM_CLASSES)
        cnn_model.summary()
        train_network(cnn_model, train_gen, val_gen, epochs=15, model_name='custom_cnn.h5')

    # --- STEP 4: Transfer Learning — Build & Train ---
    transfer_model = None
    if BUILD_TRANSFER_MODEL:
        print("\n--- STEP 4: BUILD & TRAIN TRANSFER LEARNING MODEL (MobileNetV2) ---")
        transfer_model = build_transfer_model(input_shape=IMG_SHAPE, num_classes=NUM_CLASSES)
        transfer_model.summary()
        train_network(transfer_model, train_gen, val_gen, epochs=10, model_name='transfer_model.h5')

    # --- STEP 5: Fine-Tuning ---
    if FINE_TUNE_TRANSFER and transfer_model is not None:
        print("\n--- STEP 5: FINE-TUNING TRANSFER MODEL ---")
        fine_tune_model(transfer_model, train_gen, val_gen, epochs=5, model_name='transfer_model.h5')

    print("\n✅ All training steps complete. Models saved to models/")
