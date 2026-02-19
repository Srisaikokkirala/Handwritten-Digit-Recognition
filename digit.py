import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt

# Load trained model (offline)
model = load_model("digit_recognition_model.h5")

st.title("Handwritten Digit Recognition")
st.write("Upload a handwritten digit image (0–9) and click 'Predict'")
# Upload image
uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    # Convert to grayscale & resize
    img = Image.open(uploaded_file).convert("L")
    img = img.resize((28, 28))

    # Show uploaded image
    st.image(img, caption="Uploaded Image", width=150)

    # Add a Predict button
    if st.button("Predict"):
        # Preprocess
        img_array = np.array(img)
        img_array = img_array / 255.0
        img_array = img_array.reshape(1, 28, 28)

        # Predict
        prediction = model.predict(img_array)
        digit = np.argmax(prediction)

        # Show result
        st.success(f"Predicted Digit: {digit}")
