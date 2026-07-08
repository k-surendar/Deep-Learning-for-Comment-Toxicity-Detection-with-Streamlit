import streamlit as st
import tensorflow as tf
import pickle
import re
import nltk

from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# --------------------------------------------------
# Streamlit Page
# --------------------------------------------------

st.set_page_config(
    page_title="Comment Toxicity Detection",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ Deep Learning Comment Toxicity Detection")
st.write("Predict whether a comment is **Toxic** or **Non-Toxic** using an LSTM Deep Learning model.")

# --------------------------------------------------
# Load Model
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "toxicity_model.h5",
        compile=False
    )
    return model

model = load_model()

# --------------------------------------------------
# Load Tokenizer
# --------------------------------------------------

@st.cache_resource
def load_tokenizer():
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return tokenizer

tokenizer = load_tokenizer()

# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

MAX_LEN = 100

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict_comment(comment):

    cleaned = clean_text(comment)

    seq = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(seq, maxlen=MAX_LEN)

    probability = float(model.predict(padded, verbose=0)[0][0])

    label = "Toxic" if probability >= 0.5 else "Non-Toxic"

    return cleaned, probability, label

# --------------------------------------------------
# User Input
# --------------------------------------------------

comment = st.text_area(
    "Enter your comment",
    height=150,
    placeholder="Type your comment here..."
)

if st.button("Predict"):

    if comment.strip() == "":
        st.warning("Please enter a comment.")

    else:

        cleaned, probability, label = predict_comment(comment)

        st.subheader("Prediction Result")

        if label == "Toxic":
            st.error("🚨 Toxic Comment Detected")
        else:
            st.success("✅ Non-Toxic Comment")

        st.metric("Toxicity Score", f"{probability:.2%}")

        st.progress(float(probability))

        st.markdown("---")

        st.subheader("Prediction Details")

        st.write("**Original Comment**")
        st.code(comment)

        st.write("**Cleaned Comment**")
        st.code(cleaned)

        st.write("**Token Sequence**")
        st.write(tokenizer.texts_to_sequences([cleaned]))

        st.write("**Prediction Probability**")
        st.write(probability)

# --------------------------------------------------
# Sample Comments
# --------------------------------------------------

st.markdown("---")
st.subheader("Try Sample Comments")

samples = [
    "I hate you",
    "You are an idiot",
    "I will kill you",
    "You are stupid",
    "Have a nice day",
    "Thank you so much",
    "You are amazing"
]

for sample in samples:

    if st.button(sample):

        cleaned, probability, label = predict_comment(sample)

        st.write("###", sample)

        if label == "Toxic":
            st.error("🚨 Toxic Comment")
        else:
            st.success("✅ Non-Toxic Comment")

        st.write(f"Probability : {probability:.4f}")