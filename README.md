# 🛡️ Deep Learning for Comment Toxicity Detection with Streamlit

## 📌 Project Overview

Online communities generate millions of comments every day. While these platforms encourage communication, they also face challenges such as abusive language, hate speech, insults, and toxic comments.

This project develops a Deep Learning-based NLP model capable of automatically detecting whether a user comment is toxic or non-toxic. A Streamlit web application provides real-time predictions for individual comments and supports bulk predictions using CSV uploads.

---

# 🎯 Objectives

- Detect toxic comments using Deep Learning.
- Perform NLP preprocessing.
- Build an interactive Streamlit web application.
- Support real-time predictions.
- Enable bulk prediction using CSV files.
- Help moderators improve online community safety.

---

# 🚀 Business Use Cases

- Social Media Platforms
- Online Forums
- Content Moderation Services
- Brand Safety
- Educational Platforms
- News Websites

---

# 🛠 Technologies Used

- Python
- TensorFlow / Keras
- Deep Learning
- Natural Language Processing (NLP)
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib

---

# 📂 Project Structure

```
Comment-Toxicity-Detection/

│── app.py
│── train_model.py
│── requirements.txt
│── README.md

│
├── model/
│ ├── toxicity_model.h5
│ ├── tokenizer.pkl
│ └── label_encoder.pkl

├── utils/
│ ├── preprocessing.py
│ └── helper.py

├── notebook/
│ └── Toxicity_Detection.ipynb

├── data/
│ └── sample_comments.csv

├── images/
│ ├── home.png
│ ├── prediction.png
│ └── upload.png
```

---

# 📊 Dataset

The dataset contains user-generated comments labeled as:

- Toxic
- Non-Toxic

Example:

| Comment | Label |
|----------|-------|
| You are amazing! | Non-Toxic |
| I hate you. | Toxic |

---

# 🔍 Data Preprocessing

- Lowercase conversion
- Remove punctuation
- Remove stopwords
- Tokenization
- Padding sequences
- Text vectorization

---

# 🧠 Deep Learning Model

Model Architecture:

- Embedding Layer
- LSTM
- Dense Layer
- Dropout
- Output Layer (Sigmoid)

Loss Function:

Binary Crossentropy

Optimizer:

Adam

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score

---

# 🌐 Streamlit Features

✅ Real-time Comment Prediction

✅ Bulk CSV Prediction

✅ Model Performance Visualization

✅ User-friendly Interface

---

# 📈 Results

The trained model successfully identifies toxic comments with high accuracy and provides instant predictions through the Streamlit web application.

---

# 📷 Application Screenshots

## Home Page

<img width="1502" height="867" alt="image" src="https://github.com/user-attachments/assets/7792b427-94e4-48f5-8d99-90817b37b3bd" />


---

## Prediction Page

(Add screenshot here)

---

## Bulk Prediction

(Add screenshot here)

---

## Model Performance

(Add screenshot here)

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Comment-Toxicity-Detection.git
