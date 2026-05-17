from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import json, io, base64, os

app = Flask(__name__)

# Load TFLite model and class names once at startup
interpreter = tf.lite.Interpreter(model_path='wildlife_classifier.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open('class_names.json') as f:
    CLASS_NAMES = json.load(f)

ANIMAL_INFO = {
    "dog": "Domestic dog — most common pet worldwide.",
    "cat": "Domestic cat — independent and agile predator.",
    "horse": "Horse — herbivore domesticated for transport and sport.",
    "elephant": "Elephant — largest land animal, highly intelligent.",
    "butterfly": "Butterfly — insect known for its colourful wing patterns.",
    "chicken": "Chicken — most common bird, farmed worldwide.",
    "cow": "Cow — domesticated for dairy and meat production.",
    "sheep": "Sheep — farmed for wool and meat.",
    "spider": "Spider — arachnid that uses webs to catch prey.",
    "squirrel": "Squirrel — small rodent known for storing food."
}

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)

def predict(image_bytes):
    img_array = preprocess_image(image_bytes)
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]
    top3_idx = np.argsort(predictions)[::-1][:3]
    results = [
        {
            "class": CLASS_NAMES[idx],
            "confidence": round(float(predictions[idx]) * 100, 2),
            "info": ANIMAL_INFO.get(CLASS_NAMES[idx], "")
        }
        for idx in top3_idx
    ]
    return results

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400
    results = predict(file.read())
    return jsonify({"predictions": results, "status": "success"})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)