
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Skin Disease Classification",
    page_icon="🔬",
    layout="centered"
)

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models_mobilenet/best_mobilenet.keras"
    )

model = load_model()

# =====================================
# 3. LOAD CLASS NAMES
# =====================================

with open("models_mobilenet/class_names.json", "r") as f:
    class_names = json.load(f)

# Check model output and class count
if len(class_names) != model.output_shape[-1]:
    st.error("Model output and class names do not match.")
    st.stop()

# =====================================
# 4. APPLICATION HEADING
# =====================================

st.title("AI-Based Skin Disease Classification")

st.write(
    "Upload a skin image to classify it "
    "using the fine-tuned MobileNetV2 model."
)

st.info("Model Test Accuracy: 77.42%")

# =====================================
# 5. IMAGE UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Choose a skin image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        # Read image
        image = Image.open(uploaded_file).convert("RGB")

        # Display image
        st.image(
            image,
            caption="Uploaded Skin Image",
            use_container_width=True
        )

        # =================================
        # 6. IMAGE PREPROCESSING
        # =================================

        image_array = np.array(
            image,
            dtype=np.float32
        )

        # Resize image
        image_array = tf.image.resize(
            image_array,
            (160, 160),
            method="bilinear"
        ).numpy()

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # IMPORTANT:
        # Do NOT apply preprocess_input here.
        # Your trained model already contains
        # its own Rescaling layer.

        # =================================
        # 7. MODEL PREDICTION
        # =================================

        predictions = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        predicted_class = class_names[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        # =================================
        # 8. DISPLAY PREDICTION
        # =================================

        st.subheader("Prediction Result")

        st.success(
            f"Predicted Class: {predicted_class}"
        )

        st.write(
            f"Highest Model Score: {confidence:.2f}%"
        )

        # =================================
        # 9. DISPLAY ALL CLASS SCORES
        # =================================

        st.subheader("Prediction Scores")

        for i, name in enumerate(class_names):

            score = float(predictions[0][i])

            st.write(
                f"{name}: {score * 100:.2f}%"
            )

            st.progress(score)

        # =================================
        # 10. EDUCATIONAL DISCLAIMER
        # =================================

        st.warning(
            "This is an educational AI prediction, "
            "not a medical diagnosis. Model scores "
            "do not indicate diagnostic certainty. "
            "Please consult a qualified healthcare "
            "professional for medical concerns."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
