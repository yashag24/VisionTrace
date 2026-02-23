# 🧠 AI vs Real Image Detection using Deep CNNs

A deep learning project to classify images as **AI-generated** or **Real photographs** using transfer learning on modern CNN architectures.

---

## 📌 Project Overview

With the rapid growth of generative AI, distinguishing synthetic images from real ones is a crucial task in digital forensics and content authenticity.

This project trains and evaluates:

- EfficientNetB0
- ResNet50V2
- ResNet152V2

for high accuracy AI-vs-Real image classification.

---

## 📂 Dataset

**Real and Fake Images Dataset for Image Forensics**  
Kaggle Link: https://www.kaggle.com/datasets/shivamardeshna/real-and-fake-images-dataset-for-image-forensics

### Dataset Structure

```
Data Set 1/
Data Set 2/
Data Set 3/
Data Set 4/
├── train/
├── validation/
└── test/
```

Each dataset contains both AI-generated and real images.

---

## 🏗️ Models Used

| Model | Description |
|-------|-------------|
| EfficientNetB0 | Lightweight baseline |
| ResNet50V2 | Balanced CNN |
| ResNet152V2 | Deep high-accuracy CNN |

---

## 🔄 Training Pipeline

- Preprocessing using model-specific normalization
- Data augmentation
- Transfer learning
- Fine-tuning
- Checkpoint saving
- Learning rate scheduling

---

## 📁 Project Structure

```
project/
├── train.py
├── test.py
├── README.md
├── models/
└── data/
```

---

## 🚀 Training

```bash
python train.py
```

Training automatically:

- Loads all datasets
- Applies preprocessing
- Saves best model
- Resumes if interrupted

---

## 🔍 Testing

```python
predict_image("image.jpg")
```

**Example Output:**

```
Prediction: AI GENERATED IMAGE
Confidence: 92.41%
```

---

## 📊 Confidence Meaning

| Score | Meaning |
|-------|---------|
| 0.90  | 90% AI  |
| 0.10  | 90% Real |
| 0.50  | Uncertain |

---

## 🛠️ Technologies

- Python
- TensorFlow / Keras
- Transfer Learning
- CNNs
- Kaggle GPU

---

## 🎯 Applications

- Deepfake detection
- AI content moderation
- Digital forensics
- Research projects

---

## 📌 Future Enhancements

- Vision Transformers
- Real-time inference
- Ensemble models
- Explainability tools

---

## 🙌 Credits

Dataset by [Shivam Ardeshna](https://www.kaggle.com/datasets/shivamardeshna/real-and-fake-images-dataset-for-image-forensics) (Kaggle)  
Developed using TensorFlow & Keras

---

## ⭐ Star the Repo

If you find this project useful, please ⭐ the repository!
