# app.py
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from src.preprocess import preprocess_image
import numpy as np

app = Flask(__name__)
model = load_model("models/mnist_cnn.h5")

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']
    img_array = preprocess_image(file)
    pred = model.predict(img_array)
    digit = int(np.argmax(pred))
    return jsonify({"digit": digit})

if __name__ == "__main__":
    app.run(debug=True)