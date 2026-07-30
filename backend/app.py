from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import main
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ----------------------------------------------
# Paths (portable – based on project directory)
# ----------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = r"C:/Users/om sai ram/Downloads/sign language/dataset"
upload_folder = os.path.join(BASE_DIR, "uploads")

os.makedirs(upload_folder, exist_ok=True)
app.config["UPLOAD_FOLDER"] = upload_folder

# ----------------------------------------------
# Load Model
# ----------------------------------------------
model_path = os.path.join(BASE_DIR, "best_symbol_model.keras")
model = tf.keras.models.load_model(model_path)

# ----------------------------------------------
# Create Sign Dictionary
# ----------------------------------------------
sign_dict = main.create_sign_dict(dataset_path)

# ----------------------------------------------
# Precompute Class Labels
# ----------------------------------------------
datagen = ImageDataGenerator(rescale=1.0 / 255)
generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False,
)
class_labels = list(generator.class_indices.keys())

# ----------------------------------------------
# Home Page
# ----------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

# ----------------------------------------------
# Convert text → sign images
# ----------------------------------------------
@app.route("/convert", methods=["POST"])
def convert():
    data = request.get_json()
    text = data.get("text", "")
    images = []

    # Clean text → remove unwanted characters
    text = "".join([c for c in text if c.isalnum() or c == " "]).upper()

    for char in text:
        if char in sign_dict:
            full_path = sign_dict[char]

            # Convert full path → relative path inside dataset folder
            relative_path = os.path.relpath(full_path, dataset_path).replace("\\", "/")

            images.append(f"/dataset/{relative_path}")

    return jsonify({"images": images})

# ----------------------------------------------
# Serve Dataset Images
# ----------------------------------------------
@app.route("/dataset/<path:filename>")
def serve_dataset(filename):
    return send_from_directory(dataset_path, filename)

# ----------------------------------------------
# Predict uploaded image (camera or file)
# ----------------------------------------------
@app.route("/predict_image", methods=["POST"])
def predict_image():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    img_file = request.files["image"]
    filename = secure_filename(img_file.filename)
    save_path = os.path.join(upload_folder, filename)
    img_file.save(save_path)

    # Preprocess the image
    img = image.load_img(save_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Model prediction
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions[0])
    predicted_label = class_labels[predicted_class_index]

    return jsonify({"prediction": predicted_label})

# ----------------------------------------------
# Run Flask App
# ----------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
