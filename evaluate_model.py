
import tensorflow as tf
import numpy as np
import json
import os

from sklearn.metrics import classification_report, confusion_matrix

# =====================================
# 1. CONFIGURATION
# =====================================

TEST_DIR = "dataset_split/test"

MODEL_PATH = "models_mobilenet/best_mobilenet.keras"

CLASS_NAMES_PATH = "models_mobilenet/class_names.json"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

# =====================================
# 2. LOAD TEST DATASET
# =====================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
    interpolation="bilinear"
)

directory_class_names = test_ds.class_names

# =====================================
# 3. LOAD CLASS NAMES
# =====================================

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

if class_names != directory_class_names:
    raise ValueError(
        "Class names or class order do not match!"
    )

# =====================================
# 4. LOAD TRAINED MODEL
# =====================================

model = tf.keras.models.load_model(MODEL_PATH)

if len(class_names) != model.output_shape[-1]:
    raise ValueError(
        "Model output and class count do not match!"
    )

# =====================================
# 5. EVALUATE MODEL
# =====================================

test_loss, test_accuracy = model.evaluate(test_ds)

print("\n========== MOBILENETV2 RESULTS ==========")

print("Test Loss:", test_loss)

print("Test Accuracy:", test_accuracy * 100, "%")

# =====================================
# 6. GET ACTUAL LABELS
# =====================================

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

y_true = np.argmax(y_true, axis=1)

# =====================================
# 7. GET PREDICTIONS
# =====================================

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)

# =====================================
# 8. CLASSIFICATION REPORT
# =====================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)

# =====================================
# 9. CONFUSION MATRIX
# =====================================

print("\n========== CONFUSION MATRIX ==========")

print(
    confusion_matrix(y_true, y_pred)
)

# =====================================
# 10. TEST SINGLE IMAGE
# =====================================

img_path = os.path.join(
    TEST_DIR,
    "acne",
    "acne-cystic-1.jpeg"
)

if not os.path.exists(img_path):
    raise FileNotFoundError(
        f"Image not found: {img_path}"
    )

img = tf.keras.utils.load_img(
    img_path,
    target_size=IMG_SIZE,
    interpolation="bilinear"
)

img_array = tf.keras.utils.img_to_array(img)

img_array = np.expand_dims(
    img_array,
    axis=0
)

# Do NOT apply preprocess_input.
# The model already contains a Rescaling layer.

# =====================================
# 11. PREDICT SINGLE IMAGE
# =====================================

pred = model.predict(
    img_array,
    verbose=0
)

print("\n========== SINGLE IMAGE PREDICTION ==========")

for i, name in enumerate(class_names):

    print(
        f"{name}: {pred[0][i] * 100:.2f}%"
    )

predicted_index = np.argmax(pred[0])

print(
    "\nPredicted:",
    class_names[predicted_index]
)
