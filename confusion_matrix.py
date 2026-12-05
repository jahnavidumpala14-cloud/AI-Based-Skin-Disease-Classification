
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/test",
    image_size=(128, 128),
    batch_size=32,
    label_mode="categorical",
    shuffle=False
)

class_names = test_ds.class_names

# Load saved model
model = tf.keras.models.load_model(
    "models/best_skin_model.keras"
)

# Get actual labels
y_true = np.concatenate([
    np.argmax(labels.numpy(), axis=1)
    for images, labels in test_ds
])

# Get model predictions
predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# Create confusion matrix
cm = tf.math.confusion_matrix(
    y_true,
    y_pred,
    num_classes=len(class_names)
).numpy()

# Print confusion matrix
print("\nClass Names:", class_names)
print("\nConfusion Matrix:")
print(cm)

# Display confusion matrix
plt.figure(figsize=(8, 6))

plt.imshow(cm, cmap="Blues")
plt.title("Skin Disease Classification - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(range(len(class_names)), class_names, rotation=45)
plt.yticks(range(len(class_names)), class_names)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()

plt.savefig("models/confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")
