from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import tensorflow as tf
from keras.preprocessing import image
import numpy as np
import shutil

app = FastAPI()

# Load your trained model
model = tf.keras.models.load_model("waste_model.keras")

# Class labels
class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save the uploaded file temporarily
    with open("temp.jpg", "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load and preprocess the image
    img = image.load_img("temp.jpg", target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize

    # Make prediction
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[0][predicted_index])

    # Return prediction
    return {"class": predicted_class, "confidence": confidence}
