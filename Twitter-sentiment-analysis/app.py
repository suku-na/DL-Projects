
import streamlit as st
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

# Get the directory containing app.py
BASE_DIR = Path(__file__).resolve().parent

# Load model and tokenizer
@st.cache_resource
def load_resources():
    model = load_model(BASE_DIR / "model.h5")

    with open(BASE_DIR / "tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


model, tokenizer = load_resources()

# Streamlit UI
st.title("Twitter Sentiment Analysis")

tweet = st.text_area("Enter the tweet:")

if st.button("Predict sentiment"):
    if tweet.strip():
        sequences = tokenizer.texts_to_sequences([tweet])

        sequences = pad_sequences(
            sequences,
            padding="post",
            maxlen=99
        )

        prediction = model.predict(sequences, verbose=0)
        predicted_class = np.argmax(prediction, axis=1)[0]

        sentiment_map = {
            0: "Negative",
            1: "Neutral",
            2: "Positive"
        }

        st.success(f"Sentiment: {sentiment_map[predicted_class]}")
    else:
        st.warning("Please enter a tweet.")



