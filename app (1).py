import streamlit as st
import pandas as pd
import pickle

# Load files
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

df = pd.read_csv("chatbot_clean.csv")

st.set_page_config(page_title="AI Chatbot", page_icon="🤖")

st.title("🤖 AI Chatbot")

user_input = st.text_input("Type your message")

if st.button("Send"):

    if user_input.strip() != "":

        text = vectorizer.transform([user_input])

        predicted_intent = model.predict(text)[0]

        response = df[df["intent"] == predicted_intent]["response"].iloc[0]

        st.success(response)