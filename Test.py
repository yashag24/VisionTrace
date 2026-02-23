
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

from tensorflow.keras.applications.resnet_v2 import preprocess_input

MODEL_PATH = "models/AI_vs_Human_ResNet50V2.keras"
IMG_SIZE = 224 

if not os.path.exists(MODEL_PATH):
    print("❌ Model not found:", MODEL_PATH)
    sys.exit(1)

model = keras.models.load_model(MODEL_PATH)

print("✅ Model loaded successfully!")
print("📐 Model expects input shape:", model.input_shape)


def load_and_preprocess_image(image_path):

    img = tf.io.read_file(image_path)

    
    img = tf.image.decode_image(img, channels=3)
    img.set_shape([None, None, 3])

    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.cast(img, tf.float32)

    img = preprocess_input(img)

    return img


def predict_single(image_path, show=True):

    if not os.path.exists(image_path):
        print("❌ Image not found:", image_path)
        return

    img = load_and_preprocess_image(image_path)
    img = tf.expand_dims(img, axis=0)  

    pred = model.predict(img, verbose=0)[0][0]

    label = "AI Generated" if pred <= 0.5 else "Real"
    confidence = pred if pred >= 0.5 else (1 - pred)

    print("\n📷 Image:", image_path)
    print(f"Prediction : {label}")
    print(f"Confidence : {confidence*100:.2f}%")

    if show:
        plt.imshow(plt.imread(image_path))
        plt.title(f"{label} ({confidence*100:.1f}%)")
        plt.axis("off")
        plt.show()


def predict_folder(folder_path):

    if not os.path.isdir(folder_path):
        print("❌ Folder not found:", folder_path)
        return

    images = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if len(images) == 0:
        print("❌ No images found in folder!")
        return

    print(f"\n📂 Found {len(images)} images\n")

    for img_name in images:

        path = os.path.join(folder_path, img_name)

        img = load_and_preprocess_image(path)
        img = tf.expand_dims(img, 0)

        pred = model.predict(img, verbose=0)[0][0]

        label = "AI Generated" if pred <= 0.75 else "Real"
        confidence = pred if pred >= 0.5 else (1 - pred)

        print(f"{img_name:30s} | {label:14s} | {confidence*100:6.2f}%")


def main():

    print("\n==============================")
    print(" AI vs Human Image Detector ")
    print("==============================\n")

    print("1️⃣ Test Single Image")
    print("2️⃣ Test Folder")
    print("0️⃣ Exit\n")

    choice = input("Select option: ")

    if choice == "1":
        path = input("\nEnter image path: ")
        predict_single(path)

    elif choice == "2":
        folder = input("\nEnter folder path: ")
        predict_folder(folder)

    elif choice == "0":
        print("Bye 👋")

    else:
        print("❌ Invalid choice!")


if __name__ == "__main__":
    main()