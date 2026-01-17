from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
CORS(app)

# Load model
model = tf.keras.models.load_model("plant_disease_model.keras")

# Load class names
with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

print("Total classes loaded:", len(class_names))
print(class_names)

# ✅ HOME ROUTE (THIS WAS MISSING)
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    print("✅ Predict endpoint called")

    if "file" not in request.files:
        print("❌ No file key in request.files")
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    print("✅ File received:", file.filename)

    img = Image.open(file).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))

    print("✅ Predicted index:", idx)
    print("✅ Total classes:", len(class_names))

    return jsonify({
        "predicted_class": class_names[idx],
        "confidence": round(confidence * 100, 2)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
