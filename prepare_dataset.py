import os
import numpy as np
from PIL import Image
from tensorflow.keras.datasets import cifar10

# Main project uploads folder
OUTPUT_FOLDER = "uploads"

# CIFAR-10 class names
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

# Classes we need for this project
SELECTED_CLASSES = {
    0: "airplane",
    1: "car",
    8: "ship"
}

# Number of images per class
IMAGES_PER_CLASS = 100

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Downloading CIFAR-10 dataset...")
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

X = np.concatenate((X_train, X_test), axis=0)
y = np.concatenate((y_train, y_test), axis=0)

counts = {
    "airplane": 0,
    "car": 0,
    "ship": 0
}

print("Saving selected images into uploads folder...")

for image, label_array in zip(X, y):
    label = int(label_array[0])

    if label in SELECTED_CLASSES:
        class_name = SELECTED_CLASSES[label]

        if counts[class_name] < IMAGES_PER_CLASS:
            counts[class_name] += 1

            filename = f"{class_name}{counts[class_name]}.png"
            file_path = os.path.join(OUTPUT_FOLDER, filename)

            img = Image.fromarray(image)
            img.save(file_path)

    if all(count >= IMAGES_PER_CLASS for count in counts.values()):
        break

print("Dataset created successfully.")
print("Images saved inside uploads folder:")
print(counts)
