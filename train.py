
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import os
import json

from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1. CONFIGURATION
# =====================================

TRAIN_DIR = "dataset_clean/train"
VAL_DIR = "dataset_clean/validation"
TEST_DIR = "dataset_clean/test"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 15
FINE_TUNE_EPOCHS = 10

MODEL_PATH = "models/best_skin_model_finetuned.keras"

os.makedirs("models", exist_ok=True)

# =====================================
# 2. LOAD DATASETS
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

print("Classes:", class_names)

if NUM_CLASSES != 5:
    raise ValueError("Expected 5 classes.")

# =====================================
# 3. CLASS WEIGHTS
# =====================================

train_labels = np.concatenate([
    np.argmax(labels.numpy(), axis=1)
    for images, labels in train_ds
])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=train_labels
)

class_weights = {
    i: float(weights[i])
    for i in range(NUM_CLASSES)
}

print("Class weights:", class_weights)

# =====================================
# 4. DATA AUGMENTATION
# =====================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.08)
])

# =====================================
# 5. MOBILENETV2
# =====================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(160, 160, 3))

x = augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# =====================================
# 6. INITIAL TRAINING
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

print("\n========== INITIAL TRAINING ==========")

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# 7. FINE-TUNING
# =====================================

print("\n========== FINE-TUNING ==========")

# Load the best initial model
model = tf.keras.models.load_model(MODEL_PATH)

base_model = model.get_layer(
    "mobilenetv2_1.00_160"
)

# Unfreeze only the last 30 layers
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

fine_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=fine_callbacks
)

# =====================================
# 8. LOAD BEST MODEL
# =====================================

best_model = tf.keras.models.load_model(MODEL_PATH)

# =====================================
# 9. FINAL TEST EVALUATION
# =====================================

test_loss, test_accuracy = best_model.evaluate(test_ds)

print("\n========== FINE-TUNED MODEL RESULTS ==========")

print("Test Loss:", test_loss)

print("Test Accuracy:", test_accuracy * 100, "%")

# =====================================
# 10. SAVE MODEL AND CLASSES
# =====================================

best_model.save("models/skin_disease_model_finetuned.keras")

with open("models/class_names_finetuned.json", "w") as f:
    json.dump(class_names, f)

# =====================================
# 11. SAVE TRAINING GRAPHS
# =====================================

accuracy = history1.history["accuracy"] + history2.history["accuracy"]

val_accuracy = (
    history1.history["val_accuracy"] +
    history2.history["val_accuracy"]
)

loss = history1.history["loss"] + history2.history["loss"]

val_loss = (
    history1.history["val_loss"] +
    history2.history["val_loss"]
)

plt.figure(figsize=(8, 5))
plt.plot(accuracy, label="Training Accuracy")
plt.plot(val_accuracy, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Fine-Tuned MobileNetV2 Accuracy")
plt.legend()
plt.savefig("models/accuracy_finetuned.png")
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(loss, label="Training Loss")
plt.plot(val_loss, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Fine-Tuned MobileNetV2 Loss")
plt.legend()
plt.savefig("models/loss_finetuned.png")
plt.show()

print("\nFine-tuning completed successfully!")
