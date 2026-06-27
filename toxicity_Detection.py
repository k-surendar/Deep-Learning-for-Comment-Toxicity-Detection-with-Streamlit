import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ----------------------------
# PAGE CONFIG
# ----------------------------

st.set_page_config(
    page_title="Comment Toxicity Detection",
    page_icon="💬",
    layout="wide"
)

# ----------------------------
# LOAD NLTK
# ----------------------------

nltk.download('stopwords')
nltk.download('wordnet')

# ----------------------------
# LOAD MODEL & TOKENIZER
# ----------------------------

model = tf.keras.models.load_model("toxicity_model.h5")

with open("tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

# Load cleaned dataset
df = pd.read_csv("clean_train.csv")

# ----------------------------
# TEXT PREPROCESSING
# ----------------------------

lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stopwords.words('english')
    ]

    return " ".join(words)

# ----------------------------
# PREDICTION FUNCTION
# ----------------------------

def predict_toxicity(comment):

    cleaned = clean_text(comment)

    seq = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        seq,
        maxlen=100
    )

    prediction = model.predict(
        padded,
        verbose=0
    )

    return float(prediction[0][0])

# ----------------------------
# TITLE
# ----------------------------

st.title("💬 Deep Learning for Comment Toxicity Detection")

st.markdown("""
This application predicts whether a comment is toxic or non-toxic using a Deep Learning model.
""")

# ----------------------------
# SIDEBAR
# ----------------------------

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Data Insights",
        "Single Prediction",
        "Bulk Prediction",
        "Model Performance"
    ]
)

# ==========================================================
# DATA INSIGHTS
# ==========================================================

if menu == "Data Insights":

    st.header("📊 Dataset Insights")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Dataset Shape")

    st.write(df.shape)

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum().reset_index())

    st.subheader("Toxic vs Non-Toxic Distribution")

    toxicity_counts = df["toxic"].value_counts()

    fig, ax = plt.subplots(figsize=(6,4))

    ax.bar(
        toxicity_counts.index.astype(str),
        toxicity_counts.values
    )

    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title("Toxic vs Non Toxic")

    st.pyplot(fig)

# ==========================================================
# SINGLE PREDICTION
# ==========================================================

elif menu == "Single Prediction":

    st.header("🔍 Real-Time Toxicity Detection")

    comment = st.text_area(
        "Enter a Comment",
        height=150
    )

    if st.button("Predict Toxicity"):

        if comment.strip() == "":
            st.warning("Please enter a comment.")
        else:

            score = predict_toxicity(comment)

            st.subheader("Prediction Result")

            st.write(
                f"**Toxicity Score:** {score:.4f}"
            )

            if score > 0.5:
                st.error("⚠ Toxic Comment")
            else:
                st.success("✅ Non-Toxic Comment")

    st.markdown("---")

    st.subheader("🧪 Sample Test Cases")

    st.code("You are an idiot")
    st.code("I hate everyone here")
    st.code("Thank you for your help")
    st.code("Have a wonderful day")

# ==========================================================
# BULK CSV PREDICTION
# ==========================================================

elif menu == "Bulk Prediction":

    st.header("📂 Bulk CSV Prediction")

    st.info(
        "Upload a CSV file containing a column named 'comment_text'"
    )

    uploaded_file = st.file_uploader(
        "Choose CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        bulk_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")

        st.dataframe(bulk_df.head())

        if "comment_text" not in bulk_df.columns:

            st.error(
                "CSV must contain 'comment_text' column."
            )

        else:

            predictions = []

            progress = st.progress(0)

            total = len(bulk_df)

            for i, text in enumerate(
                bulk_df["comment_text"]
            ):

                score = predict_toxicity(text)

                predictions.append(score)

                progress.progress(
                    (i + 1) / total
                )

            bulk_df["toxicity_score"] = predictions

            bulk_df["prediction"] = np.where(
                bulk_df["toxicity_score"] > 0.5,
                "Toxic",
                "Non Toxic"
            )

            st.subheader("Prediction Results")

            st.dataframe(
                bulk_df.head()
            )

            csv = bulk_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Predictions",
                data=csv,
                file_name="toxicity_predictions.csv",
                mime="text/csv"
            )

# ==========================================================
# MODEL PERFORMANCE
# ==========================================================

elif menu == "Model Performance":

    st.header("📈 Model Performance")

    # Replace these with your actual values
    accuracy = 94.2
    precision = 93.8
    recall = 92.9
    f1_score = 93.3

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy",
        f"{accuracy}%"
    )

    col2.metric(
        "Precision",
        f"{precision}%"
    )

    col1.metric(
        "Recall",
        f"{recall}%"
    )

    col2.metric(
        "F1 Score",
        f"{f1_score}%"
    )

    st.markdown("---")

    st.subheader("Confusion Matrix")

    # Replace with your actual confusion matrix
    cm = [
        [2800, 100],
        [150, 2200]
    ]

    fig, ax = plt.subplots(
        figsize=(6,4)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

    st.markdown("---")

    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Simple RNN",
            "LSTM"
        ],
        "Accuracy": [
            91.8,
            94.2
        ]
    })

    st.dataframe(comparison)

    fig2, ax2 = plt.subplots(
        figsize=(6,4)
    )

    ax2.bar(
        comparison["Model"],
        comparison["Accuracy"]
    )

    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("RNN vs LSTM")

    st.pyplot(fig2)

    st.success(
        "LSTM achieved the highest accuracy and was selected for deployment."
    )