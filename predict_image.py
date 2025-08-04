import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# Load the trained model
model = tf.keras.models.load_model("waste_model.keras")
print("Model loaded!")

# Manually define your class labels (update this list to match your dataset folders)
class_labels = ['Cardboard', 'Glass', 'Metal', 'Organic', 'Paper', 'Plastic', 'Trash']  # Replace with actual folder names if different

# Path to test image
img_path = "test_image.jpg"

# Check if test image exists
if not os.path.exists(img_path):
    raise FileNotFoundError(f"Test image '{img_path}' not found!")

# Load and preprocess the image
img = image.load_img(img_path, target_size=(150, 150))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

# Predict the class
predictions = model.predict(img_array)
predicted_index = np.argmax(predictions)
confidence = round(100 * np.max(predictions), 2)

# Output prediction
predicted_label = class_labels[predicted_index]
print(f"Predicted class: {predicted_label} ({confidence}%)")


