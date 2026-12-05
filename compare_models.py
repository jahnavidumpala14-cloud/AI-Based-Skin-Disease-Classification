
import tensorflow as tf
import json

TEST_DIR = "dataset_clean/test"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

models = [
    "models/best_skin_model_finetuned.keras",
    "models/skin_disease_model_finetuned.keras"
]

for path in models:
    print("\nEvaluating:", path)

    model = tf.keras.models.load_model(path)

    loss, accuracy = model.evaluate(test_ds, verbose=0)

    print("Test Loss:", loss)
    print("Test Accuracy:", accuracy * 100, "%")
