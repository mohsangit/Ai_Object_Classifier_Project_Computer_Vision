import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths
DATASET_FOLDER = "uploads"
MODEL_FOLDER = "model"
MODEL_PATH = os.path.join(MODEL_FOLDER, "object_classifier.h5")
CLASS_NAMES_PATH = os.path.join(MODEL_FOLDER, "class_names.txt")

IMG_SIZE = 128

# Create model folder if not exists
os.makedirs(MODEL_FOLDER, exist_ok=True)


def get_label_from_filename(filename):
    """
    This function reads file name and creates class label.
    Example:
    airplane1.jpg -> airplane
    cars2.jpg -> car
    ship5.jpg -> ship
    """

    name = os.path.splitext(filename)[0].lower()

    # Remove numbers from filename
    label = ''.join([char for char in name if not char.isdigit()])

    # Clean common plural names
    label = label.strip()

    if label.startswith("cars"):
        label = "car"
    elif label.startswith("car"):
        label = "car"
    elif label.startswith("airplane"):
        label = "airplane"
    elif label.startswith("ship"):
        label = "ship"

    return label


def load_dataset():
    images = []
    labels = []

    print("Loading dataset...")

    for filename in os.listdir(DATASET_FOLDER):
        file_path = os.path.join(DATASET_FOLDER, filename)

        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image = cv2.imread(file_path)

        if image is None:
            print(f"Skipped unreadable image: {filename}")
            continue

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        image = image / 255.0

        label = get_label_from_filename(filename)

        images.append(image)
        labels.append(label)

    return np.array(images), np.array(labels)


# Load images and labels
X, y_labels = load_dataset()

if len(X) == 0:
    print("No images found in uploads folder.")
    exit()

# Get class names
class_names = sorted(list(set(y_labels)))
print("Detected classes:", class_names)

# Convert labels to numbers
label_to_index = {label: index for index, label in enumerate(class_names)}
y = np.array([label_to_index[label] for label in y_labels])

# Convert to categorical format
y = to_categorical(y, num_classes=len(class_names))

# Save class names
with open(CLASS_NAMES_PATH, "w") as file:
    for class_name in class_names:
        file.write(class_name + "\n")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# Create CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.5),

    Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training model...")

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=16),
    validation_data=(X_test, y_test),
    epochs=20
)

# Save model
model.save(MODEL_PATH)

print("Model trained successfully.")
print(f"Model saved at: {MODEL_PATH}")
print(f"Class names saved at: {CLASS_NAMES_PATH}")