import os
import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = load_model(
    os.path.join(BASE_DIR, "nextword_model.keras"),
    compile=False
)

with open(os.path.join(BASE_DIR, "tokenizer.pkl"), "rb") as file:
    tokenizer = pickle.load(file)

 # reverse_index just makes our prediction look more human readable. then tex+= makes appended data.
reverse_index = {idx: word for word,idx in tokenizer.word_index.items()}   

max_len = 43

 
 ### Function logic Explaination:
 # This function generates new words for us. Initially when user doesn't provides any text so we use seed_text as a 
 # starting context, Then we are converting text to sequences as seq, then we apply padding, then preding the output,
 # then we use pos = np.argmax (whatever we are getting through model at dense layer our model should be predicting 
 # probabilty dist so argmax does gets us most probable value index out of all probabilty indexes).
 
 # loop keeps on running based on number of words needed max 10 by default. And it will be like a iterative text genration.

def generate_text(seed_text,num_words = 10): #kitne words user ko prediction me chahiye so 10 words by defaut
    text = seed_text
    for _ in range(num_words):
        seq = tokenizer.texts_to_sequences([text])[0]
        padded = pad_sequences([seq],maxlen = max_len,padding = 'pre')
        preds = model.predict(padded,verbose = 0)
        pos = np.argmax(preds)
        next_words = reverse_index.get(pos," ")
        text += " " + next_words
    return text

st.title("Next word prediction with deep learning")

seed = st.text_input('Enter a starting text:','Hello')

num_words = st.slider("Number of words to generate 1,20,10")

if st.button('Generate'):
    result = generate_text(seed,num_words)
    st.write(result)


