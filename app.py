import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # hide TF logs

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image

# Initialize Flask app
app = Flask(__name__)

# Load your model
model = tf.keras.models.load_model("efficientnetb0_from_scratch_final.h5", compile=False)
CLASS_NAMES = ["safe", "safe", "Fire", "safe"]
IMAGE_SIZE = (224, 224)

# Homepage
@app.route('/')
def index():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    image = Image.open(file.stream).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    pred_class = CLASS_NAMES[np.argmax(preds[0])]
    confidence = round(float(np.max(preds[0]) * 100), 2)

    return render_template('index.html', prediction=pred_class, confidence=confidence)

# Port fix for Render
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 3000))
    app.run(host="0.0.0.0", port=port, debug=False)
