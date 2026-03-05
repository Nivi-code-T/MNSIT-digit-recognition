# src/predict.py
from tensorflow.keras.models import load_model
from src.preprocess import preprocess_image
import numpy as np

# Load trained model
model = load_model("models/mnist_cnn.h5")

def predict_digit(file_path):
    img_array = preprocess_image(file_path)
    pred = model.predict(img_array)
    digit = int(np.argmax(pred))
    return digit

# Example usage
if __name__ == "__main__":
    file = "test_digit.png"  # replace with your image path
    print("Predicted digit:", predict_digit(file))