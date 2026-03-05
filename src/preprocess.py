# src/preprocess.py
from PIL import Image
import numpy as np

def preprocess_image(file_path):
    """
    Load image, convert to grayscale, resize to 28x28, normalize
    """
    img = Image.open(file_path).convert('L').resize((28,28))
    img_array = np.array(img).reshape(1,28,28,1) / 255.0
    return img_array