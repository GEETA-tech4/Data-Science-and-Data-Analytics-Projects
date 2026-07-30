import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------------------
# Load the trained model
# ---------------------------
model = tf.keras.models.load_model("best_symbol_model.keras")

# ---------------------------
# Path to the image to predict
# ---------------------------
img_path = r"C:\pravara infotech\sign language\dataset\5\90.jpg"

# ---------------------------
# Preprocess the image
# ---------------------------
# Resize to match model's expected input
img = image.load_img(img_path, target_size=(224, 224))  # <-- change to 224x224
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0  # normalize

# ---------------------------
# Predict
# ---------------------------
predictions = model.predict(img_array)
predicted_class_index = np.argmax(predictions[0])

# ---------------------------
# Get class labels from dataset
# ---------------------------
datagen = ImageDataGenerator(rescale=1./255)
generator = datagen.flow_from_directory(
    r"C:\pravara infotech\sign language\dataset",
    target_size=(224, 224),   # match the preprocessing
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)
class_labels = list(generator.class_indices.keys())

# ---------------------------
# Print the predicted class
# ---------------------------
print(f"Predicted Class: {class_labels[predicted_class_index]}")
