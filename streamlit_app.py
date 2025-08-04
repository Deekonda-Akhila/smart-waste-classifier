import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import os

# Load the trained model
model = tf.keras.models.load_model("waste_model.keras")

# Define class labels (update if needed)
class_labels = ['Cardboard', 'Glass', 'Metal', 'Organic', 'Paper', 'Plastic', 'Trash']

# Streamlit UI
st.set_page_config(page_title="Smart Waste Classifier", layout="centered")
st.title("♻️ Smart Waste Classification")
st.write("Upload an image of waste, and the model will predict the category.")

# Image upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Show uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img = img.resize((150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)
    predicted_label = class_labels[predicted_index]
    confidence = round(100 * np.max(predictions), 2)

    # Show result
    st.success(f"Predicted Class: **{predicted_label}**")
    st.info(f"Confidence: {confidence}%")



