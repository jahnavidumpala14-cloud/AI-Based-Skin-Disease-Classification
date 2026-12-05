
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# =====================================
# 1. CONFIGURATION
# =====================================

TEST_DIR = "dataset_clean/test"
MODEL_PATH = "models/best_skin_model_finetuned.keras"
CLASS_PATH = "models/class_names_finetuned.json"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

# =====================================
# 2. LOAD CLASS NAMES
# =====================================

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

# =====================================
# 3. LOAD TEST DATASET
# =====================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

if test_ds.class_names != class_names:
    raise ValueError("Class names mismatch!")

# =====================================
# 4. LOAD FINE-TUNED MODEL
# =====================================

model = tf.keras.models.load_model(MODEL_PATH)

# =====================================
# 5. ACTUAL LABELS
# =====================================

y_true = np.concatenate([
    np.argmax(labels.numpy(), axis=1)
    for images, labels in test_ds
])

# =====================================
# 6. PREDICTED LABELS
# =====================================

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)

# =====================================
# 7. CLASSIFICATION REPORT
# =====================================

print("\n========== FINE-TUNED CLASSIFICATION REPORT ==========")

print(classification_report(
    y_true,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    digits=4,
    zero_division=0
))

# =====================================
# 8. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

print("\n========== FINE-TUNED CONFUSION MATRIX ==========")

print(cm)

# =====================================
# 9. PLOT CONFUSION MATRIX
# =====================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")

plt.title("Fine-Tuned MobileNetV2 Confusion Matrix")
plt.tight_layout()

plt.savefig("models/confusion_matrix_finetuned.png")

plt.show()

# =====================================
# 10. COMPLETION
# =====================================

print("\nFine-tuned model evaluation completed successfully!")
# =====================================
# 11. CHECK ACNE MISCLASSIFICATIONS
# =====================================

acne_index = class_names.index("acne")

acne_mask = (y_true == acne_index)

acne_total = np.sum(acne_mask)

acne_correct = np.sum(
    y_pred[acne_mask] == acne_index
)

acne_wrong = acne_total - acne_correct

print("\n========== ACNE PERFORMANCE ==========")

print("Total acne images:", acne_total)
print("Correct acne predictions:", acne_correct)
print("Incorrect acne predictions:", acne_wrong)

print("\nPredictions for actual acne images:")

for i, name in enumerate(class_names):
    count = np.sum(
        (y_true == acne_index) &
        (y_pred == i)
    )
    print(f"{name}: {count}")