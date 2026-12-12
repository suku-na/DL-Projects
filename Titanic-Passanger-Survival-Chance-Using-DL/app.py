
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
import pickle

# Get the directory where app.py is located
BASE_DIR = Path(__file__).resolve().parent

st.title("Titanic Survival Prediction")

# User inputs
pclass = st.slider("Enter the passenger class for the user", 1, 3)
sex = st.radio("Select the gender of the user", ["male", "female"])

sibsp = st.slider(
    "Enter the number of siblings/spouses aboard the Titanic",
    0, 8
)

parch = st.slider(
    "Enter the number of parents/children aboard the Titanic",
    0, 6
)

fare = st.number_input("Enter the fare paid by the passenger", min_value=0.0)

embarked = st.radio(
    "Select the port of embarkation",
    ["Southampton", "Queenstown", "Cherbourg"]
)

# Create input DataFrame
data = pd.DataFrame({
    "Pclass": [pclass],
    "Sex": [sex],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Fare": [fare],
    "Embarked": [embarked]
})

# Load model and preprocessing objects
@st.cache_resource
def load_resources():
    model = load_model(BASE_DIR / "model.h5", compile=False)

    with open(BASE_DIR / "label_encoder.pkl", "rb") as file:
        label = pickle.load(file)

    with open(BASE_DIR / "one_hot_encoder.pkl", "rb") as file:
        onehot = pickle.load(file)

    with open(BASE_DIR / "scaler.pkl", "rb") as file:
        scaler = pickle.load(file)

    return model, label, onehot, scaler


model, label, onehot, scaler = load_resources()

# Preprocessing
data["Sex"] = label.transform(data["Sex"])

embarked_encoded = onehot.transform(data[["Embarked"]])

embarked_encoded = pd.DataFrame(
    embarked_encoded,
    columns=onehot.get_feature_names_out()
)

data = pd.concat(
    [data.drop(columns=["Embarked"]), embarked_encoded],
    axis=1
)

data[["Pclass", "SibSp", "Parch", "Fare"]] = scaler.transform(
    data[["Pclass", "SibSp", "Parch", "Fare"]]
)

# Prediction
if st.button("Predict survival chance"):
    prediction = model.predict(data, verbose=0)
    probability = float(prediction[0][0])

    st.write("Probability of survival:", f"{probability:.2%}")

    if probability > 0.5:
        st.success("The passenger will survive.")
    else:
        st.error("The passenger will not survive.")
