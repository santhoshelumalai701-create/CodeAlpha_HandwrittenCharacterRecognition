import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps
from pathlib import Path


# ----------------------------------
# 1. Streamlit configuration
# ----------------------------------

st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="centered"
)


# ----------------------------------
# 2. Load your trained model
# ----------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "handwritten_character_model_v2.keras"
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH
    )


model = load_model()


# EMNIST ByClass labels
characters = (
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
)


# ----------------------------------
# 3. Preprocess the uploaded image
# ----------------------------------

def preprocess_image(image):

    # Correct image orientation
    image = ImageOps.exif_transpose(image)

    # Convert to grayscale
    image = image.convert("L")

    image_array = np.array(image)

    # Detect dark handwritten pixels
    mask = image_array < 100

    if not np.any(mask):
        return None

    # Find character boundaries
    rows, cols = np.where(mask)

    top = rows.min()
    bottom = rows.max() + 1

    left = cols.min()
    right = cols.max() + 1

    # Crop the character
    image = image.crop(
        (left, top, right, bottom)
    )

    # Convert to black ink on white background
    image = image.point(
        lambda pixel: 0 if pixel < 140 else 255
    )

    # Preserve aspect ratio
    width, height = image.size

    scale = 20 / max(width, height)

    new_width = max(
        1, int(width * scale)
    )

    new_height = max(
        1, int(height * scale)
    )

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Create a white 28 x 28 canvas
    canvas = Image.new(
        "L",
        (28, 28),
        255
    )

    # Center the character
    x = (28 - new_width) // 2
    y = (28 - new_height) // 2

    canvas.paste(
        image,
        (x, y)
    )

    # Convert to EMNIST format
    image = ImageOps.invert(canvas)

    # Normalize to 0-1
    image = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    # Add channel dimension
    image = np.expand_dims(
        image,
        axis=-1
    )

    

    return image


# ----------------------------------
# 4. Streamlit interface
# ----------------------------------

st.title(
    "Handwritten Character Recognition"
)

st.write(
    "Upload an image containing one handwritten "
    "letter or digit."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)


# ----------------------------------
# 5. Predict the character
# ----------------------------------

if uploaded_file is not None:

    original_image = Image.open(
        uploaded_file
    )

    st.subheader("Uploaded Image")

    st.image(
        original_image,
        width=300
    )

    processed_image = preprocess_image(
        original_image
    )

    if processed_image is None:

        st.error(
            "No handwritten character detected."
        )

    else:

        # Display the exact image sent to the model
        st.subheader("Processed Image")

        processed_array = np.asarray(processed_image).squeeze()

        st.image(
            processed_array,
            width=200,
            clamp=True
        )

        # Add batch dimension
        image = tf.expand_dims(
            processed_image,
            axis=0
        )

        # Predict using the trained CNN
        predictions = model.predict(
            image,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(predictions)
        )

        predicted_character = characters[
            predicted_index
        ]

        confidence = (
            predictions[predicted_index] * 100
        )

        st.subheader("Prediction")

        st.success(
            f"Character: {predicted_character}"
        )

        st.write(
            f"Confidence: {confidence:.2f}%"
        )

        # Display top 3 predictions
        st.subheader("Top 3 Predictions")

        top_3 = np.argsort(
            predictions
        )[-3:][::-1]

        for index in top_3:

            character = characters[index]

            probability = (
                predictions[index] * 100
            )

            st.write(
                f"{character}: {probability:.2f}%"
            )