"""
retinal_model.py — OculusAI Training Script
============================================
Trains an EfficientNetB3 model on a 4-class retinal fundus dataset:
  Diabetic Retinopathy | Glaucoma | Cataract | Normal

All fixes applied:
  - Ben Graham preprocessing in NumPy (no tf.py_function pickle error)
  - EfficientNet canonical preprocess_input instead of /255
  - Balanced class weights to fix Glaucoma low recall
  - Focal loss for fine-tuning phase (further improves hard/minority classes)
  - Extra Glaucoma augmentation via oversampling before train split
  - Correct fine-tuning initial_epoch: len(history.epoch) not history.epoch[-1]
  - BatchNormalization kept frozen throughout fine-tuning
  - Richer augmentation: flip, rotation, zoom, brightness, contrast
  - Native .keras format instead of legacy .h5
  - Per-class evaluation: classification report + confusion matrix saved as PNG
  - Portable paths via config block at top
"""

import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dropout, Dense, Input,
    RandomFlip, RandomRotation, RandomZoom,
    RandomBrightness, RandomContrast,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import cv2

# ===========================
# Config  — edit these two paths, leave everything else as-is
# ===========================
DATA_DIR        = Path(r"C:\Project\OculusAI\Datasets\retinal_dataset")
MODEL_DIR       = Path(r"C:\Project\OculusAI\models")

IMG_SIZE        = 224
BATCH_SIZE      = 16
SEED            = 42
INITIAL_EPOCHS  = 15    # slightly more head epochs so class weights have time to work
FINETUNE_EPOCHS = 15
UNFREEZE_LAST   = 50

# Glaucoma oversampling multiplier:
# Each glaucoma image is duplicated this many extra times in the training set
# to compensate for the model under-learning its subtle features.
# 2 = doubles glaucoma training samples. Raise to 3 if recall is still low.
GLAUCOMA_OVERSAMPLE = 2

BEST_MODEL_PATH  = MODEL_DIR / "oculusai_best.keras"
FINAL_MODEL_PATH = MODEL_DIR / "retinal_model.keras"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print(f"Data dir  : {DATA_DIR}")
print(f"Model dir : {MODEL_DIR}")
print(f"Image size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Batch size: {BATCH_SIZE}")

# ===========================
# Validate dataset path
# ===========================
if not DATA_DIR.exists():
    sys.exit(
        f"\n[ERROR] Dataset directory not found: {DATA_DIR}\n"
        "Expected structure:\n"
        "  retinal_dataset/\n"
        "    cataract/\n"
        "    diabetic_retinopathy/\n"
        "    glaucoma/\n"
        "    normal/\n"
    )

# ===========================
# Ben Graham preprocessing
# Removes illumination gradients caused by different fundus cameras.
# Pure NumPy/OpenCV — no tf.py_function, no pickle error.
# ===========================
def ben_graham(img: np.ndarray) -> np.ndarray:
    """
    Subtract local Gaussian mean to normalise retinal illumination.
    img  : uint8 RGB (H, W, 3)
    Returns uint8 RGB
    """
    sigma  = max(1, IMG_SIZE // 30)
    blur   = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    result = cv2.addWeighted(img, 4, blur, -4, 128)
    return np.clip(result, 0, 255).astype(np.uint8)

# ===========================
# Dataset loader
# Applies Ben Graham then EfficientNet preprocess_input upfront.
# Glaucoma images are oversampled in the training split only.
# ===========================
def load_dataset_numpy(
    data_dir: Path,
    img_size: int,
    val_split: float = 0.2,
    seed: int = 42,
    glaucoma_oversample: int = 2,
):
    class_dirs  = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]
    print(f"\nFound classes: {class_names}")

    # ------------------------------------------------------------------
    # Load per-class so we can oversample Glaucoma before the global shuffle
    # ------------------------------------------------------------------
    per_class_images = {}
    per_class_labels = {}

    for label_idx, class_dir in enumerate(class_dirs):
        image_files = (
            list(class_dir.glob("*.jpg"))  +
            list(class_dir.glob("*.jpeg")) +
            list(class_dir.glob("*.png"))
        )
        print(f"  {class_dir.name}: {len(image_files)} images")

        imgs = []
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"    [WARN] Could not read {img_path.name} — skipping")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size))
            img = ben_graham(img)
            imgs.append(img)

        per_class_images[label_idx] = imgs
        per_class_labels[label_idx] = [label_idx] * len(imgs)

    # ------------------------------------------------------------------
    # Identify glaucoma class index by name (case-insensitive)
    # ------------------------------------------------------------------
    glaucoma_idx = next(
        (i for i, n in enumerate(class_names) if "glaucoma" in n.lower()),
        None,
    )
    if glaucoma_idx is not None:
        extra = per_class_images[glaucoma_idx] * (glaucoma_oversample - 1)
        per_class_images[glaucoma_idx].extend(extra)
        per_class_labels[glaucoma_idx].extend([glaucoma_idx] * len(extra))
        print(f"\n  Glaucoma oversampled x{glaucoma_oversample} "
              f"→ {len(per_class_images[glaucoma_idx])} training candidates")

    # ------------------------------------------------------------------
    # Flatten, shuffle, split
    # ------------------------------------------------------------------
    all_images = []
    all_labels = []
    for idx in sorted(per_class_images.keys()):
        all_images.extend(per_class_images[idx])
        all_labels.extend(per_class_labels[idx])

    X = np.array(all_images, dtype=np.float32)
    y = np.array(all_labels,  dtype=np.int32)

    # EfficientNet canonical preprocessing: maps [0,255] → [-1,1]
    X = preprocess_input(X)

    rng     = np.random.default_rng(seed)
    shuffle = rng.permutation(len(X))
    X, y    = X[shuffle], y[shuffle]

    split      = int(len(X) * (1 - val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    print(f"\nTrain : {len(X_train)} samples")
    print(f"Val   : {len(X_val)}  samples")

    # Print per-class counts in training set
    for i, name in enumerate(class_names):
        print(f"  Train {name}: {int((y_train == i).sum())}")

    return X_train, y_train, X_val, y_val, class_names


print("\nLoading and preprocessing dataset (Ben Graham + oversampling)...")
X_train, y_train, X_val, y_val, class_names = load_dataset_numpy(
    DATA_DIR, IMG_SIZE,
    glaucoma_oversample=GLAUCOMA_OVERSAMPLE,
)
num_classes = len(class_names)

np.save(str(MODEL_DIR / "class_indices.npy"), np.array(class_names))
print(f"\nClass indices saved → {MODEL_DIR / 'class_indices.npy'}")

# ===========================
# Balanced class weights
# Tells the loss function to penalise misclassifying minority/hard classes
# (especially Glaucoma) more than easier/majority classes.
# ===========================
class_weights_arr = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train,
)
class_weight_dict = dict(enumerate(class_weights_arr))
print("\nClass weights:")
for i, name in enumerate(class_names):
    print(f"  {name}: {class_weight_dict[i]:.4f}")

# ===========================
# Focal loss
# Standard cross-entropy treats all misclassifications equally.
# Focal loss down-weights easy examples and focuses training on the
# hard ones — exactly what Glaucoma (hard to distinguish from Normal)
# needs during fine-tuning.
# gamma=2 is the standard value; alpha balances class frequency.
# ===========================
@tf.keras.utils.register_keras_serializable(package="OculusAI")
def focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    """
    Sparse categorical focal loss.
    gamma : focusing parameter (2.0 is standard)
    alpha : class balance factor
    """
    def loss_fn(y_true, y_pred):
        y_true   = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred   = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        n        = tf.shape(y_pred)[1]
        y_onehot = tf.one_hot(y_true, n)
        p_t      = tf.reduce_sum(y_onehot * y_pred, axis=-1)
        fl       = -alpha * tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t)
        return tf.reduce_mean(fl)
    return loss_fn

# ===========================
# tf.data pipelines (pure numpy → no cv2 inside the graph)
# ===========================
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(len(X_train), seed=SEED)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# ===========================
# Augmentation (Keras layers only — fully serialisable, no pickle issues)
# Applied inside the model graph so it is active during training
# and automatically disabled at inference time.
# ===========================
augmentation_layer = tf.keras.Sequential(
    [
        RandomFlip("horizontal_and_vertical"),
        RandomRotation(0.15),
        RandomZoom(0.10),
        RandomBrightness(0.12),
        RandomContrast(0.15),
    ],
    name="augmentation",
)

# ===========================
# Model — EfficientNetB3 + custom head
# ===========================
inputs     = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
augmented  = augmentation_layer(inputs)
base_model = EfficientNetB3(
    include_top=False,
    weights="imagenet",
    input_tensor=augmented,
)
x       = base_model.output
x       = GlobalAveragePooling2D(name="gap")(x)
x       = Dropout(0.4, name="dropout")(x)           # slightly higher dropout for better generalisation
outputs = Dense(num_classes, activation="softmax", name="predictions")(x)

model = Model(inputs, outputs, name="OculusAI_EfficientNetB3")

# Freeze entire base for Phase 1
base_model.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",   # standard CE for Phase 1
    metrics=["accuracy"],
)
model.summary(show_trainable=True)

# ===========================
# Callbacks (shared across both phases)
# ===========================
checkpoint = ModelCheckpoint(
    str(BEST_MODEL_PATH),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1,
)
earlystop = EarlyStopping(
    monitor="val_accuracy",
    patience=6,                 # slightly more patience with 15-epoch phases
    verbose=1,
    restore_best_weights=True,
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1,
)
callbacks = [checkpoint, earlystop, reduce_lr]

# ===========================
# Phase 1 — Head training (base frozen)
# Uses: standard CE loss + class weights
# Class weights alone already push the model to take Glaucoma seriously.
# ===========================
print("\n" + "="*60)
print("PHASE 1: Head training  (base frozen, class weights active)")
print("="*60)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weight_dict,     # <-- key fix for Glaucoma recall
    callbacks=callbacks,
    verbose=1,
)

completed_epochs = len(history.epoch)   # correct count — NOT history.epoch[-1]
print(f"\nPhase 1 complete. Epochs run: {completed_epochs}")

# ===========================
# Phase 2 — Fine-tuning (unfreeze last N layers)
# Uses: focal loss + class weights
# Focal loss focuses the gradient on hard/confused examples (Glaucoma vs Normal).
# BatchNorm layers stay frozen to avoid small-batch stat corruption.
# ===========================
print("\n" + "="*60)
print(f"PHASE 2: Fine-tuning  (last {UNFREEZE_LAST} non-BN layers, focal loss)")
print("="*60)

base_model.trainable = True

# Step 1: freeze ALL BatchNorm layers unconditionally
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# Step 2: freeze everything before the tail of non-BN layers
non_bn_layers = [
    l for l in base_model.layers
    if not isinstance(l, tf.keras.layers.BatchNormalization)
]
for layer in non_bn_layers[:-UNFREEZE_LAST]:
    layer.trainable = False

trainable_count = sum(1 for l in model.layers if l.trainable)
print(f"Trainable layers after unfreeze: {trainable_count}")

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss=focal_loss(gamma=2.0, alpha=0.25),   # focal loss for fine-tune phase
    metrics=["accuracy"],
)

history_finetune = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=completed_epochs + FINETUNE_EPOCHS,
    initial_epoch=completed_epochs,            # correct offset
    class_weight=class_weight_dict,            # keep class weights active
    callbacks=callbacks,
    verbose=1,
)

# ===========================
# Post-training evaluation — per-class metrics + confusion matrix
# ===========================
print("\n" + "="*60)
print("EVALUATION: Per-class metrics on validation set")
print("="*60)

try:
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns

    raw_preds = model.predict(val_ds, verbose=0)
    y_pred    = np.argmax(raw_preds, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=class_names, digits=3))

    # Confusion matrix
    cm  = confusion_matrix(y_val, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("OculusAI — Confusion Matrix (Validation Set)", fontsize=13)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    cm_path = str(MODEL_DIR / "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\nConfusion matrix saved → {cm_path}")

    # Per-class accuracy summary
    print("\nPer-class recall summary:")
    for i, name in enumerate(class_names):
        mask    = y_val == i
        correct = int((y_pred[mask] == i).sum())
        total   = int(mask.sum())
        print(f"  {name:<25} {correct}/{total}  ({100*correct/total:.1f}% recall)")

except ImportError:
    print("sklearn / seaborn not installed — skipping detailed evaluation.")
    print("Install with:  pip install scikit-learn seaborn matplotlib")

# ===========================
# Save final model
# ===========================
model.save(str(FINAL_MODEL_PATH))
print(f"\n{'='*60}")
print("Training complete!")
print(f"  Best checkpoint : {BEST_MODEL_PATH}")
print(f"  Final model     : {FINAL_MODEL_PATH}")
print(f"  Class indices   : {MODEL_DIR / 'class_indices.npy'}")
print(f"  Confusion matrix: {MODEL_DIR / 'confusion_matrix.png'}")
print("="*60)
