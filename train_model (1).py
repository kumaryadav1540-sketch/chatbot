import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load Dataset
df = pd.read_csv("chatbot_clean.csv")

# Input and Output
X = df["text"]
y = df["intent"]

# Vectorization
vectorizer = TfidfVectorizer()

X_vector = vectorizer.fit_transform(X)

# Model
model = LogisticRegression(max_iter=1000)

model.fit(X_vector, y)

# Save Model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model Trained Successfully!")