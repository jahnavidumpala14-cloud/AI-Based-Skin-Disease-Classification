
import tensorflow as tf
import os
import json

# Dataset paths
TRAIN_DIR = "dataset_split/train"
VAL_DIR = "dataset_split/validation"
TEST_DIR = "dataset_split/test"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 15

# Load datasets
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

# Check class order
assert val_ds.class_names == class_names
assert test_ds.class_names == class_names

# Improve dataset performance
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# Load MobileNetV2 pretrained model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# Build classification model
inputs = tf.keras.Input(shape=(160, 160, 3))

x = tf.keras.layers.Rescaling(1./127.5, offset=-1)(inputs)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Create separate folder
os.makedirs("models_mobilenet", exist_ok=True)

# Save best model
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models_mobilenet/best_mobilenet.keras",
        monitor="val_accuracy",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Load best model
best_model = tf.keras.models.load_model(
    "models_mobilenet/best_mobilenet.keras"
)

# Evaluate
test_loss, test_accuracy = best_model.evaluate(test_ds)

print("\n========== MOBILENETV2 RESULTS ==========")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# Save class names
with open("models_mobilenet/class_names.json", "w") as f:
    json.dump(class_names, f)

print("\nMobileNetV2 training completed!")
