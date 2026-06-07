import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Paths
MODEL_PATH = "model/object_classifier.h5"
CLASS_NAMES_PATH = "model/class_names.txt"
UPLOAD_FOLDER = "static/uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

IMG_SIZE = 128

# Make upload folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and class names
model = None
class_names = []

if os.path.exists(MODEL_PATH) and os.path.exists(CLASS_NAMES_PATH):
    model = load_model(MODEL_PATH)

    with open(CLASS_NAMES_PATH, "r") as file:
        class_names = [line.strip() for line in file.readlines()]

    print("Model loaded successfully.")
    print("Classes:", class_names)
else:
    print("Model not found. Please run train_model.py first.")


def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    return image


@app.route("/")
def home():
    model_status = "Model Ready" if model is not None else "Model Not Trained"
    return render_template("index.html", model_status=model_status)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": "Model not trained. Please run train_model.py first."
        })

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded."
        })

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No selected file."
        })

    filename = secure_filename(file.filename)
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(image_path)

    processed_image = preprocess_image(image_path)

    if processed_image is None:
        return jsonify({
            "error": "Invalid image file."
        })

    prediction = model.predict(processed_image)
    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100

    predicted_class = class_names[predicted_index]

    return jsonify({
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "image_path": image_path
    })


if __name__ == "__main__":
    app.run(debug=True)