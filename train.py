"""
Sentiment Classifier — Training Script
----------------------------------------
A simple, well-documented text classification pipeline using:
- TF-IDF vectorization (turns text into numeric features)
- Logistic Regression (a standard, interpretable classifier)

This is intentionally small so you can read every line and explain it
in an interview. To make this a stronger portfolio piece, swap the
sample dataset below for a real one (e.g. the IMDB Movie Reviews
dataset from Kaggle, or the Sentiment140 Twitter dataset) — the code
doesn't need to change, just the data loading step.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# -----------------------------
# 1. Load data
# -----------------------------
# Small labeled dataset for demonstration. label: 1 = positive, 0 = negative
data = {
    "text": [
        "I absolutely loved this product, it exceeded my expectations!",
        "Best purchase I've made all year, highly recommend it.",
        "Amazing quality and fast shipping, very happy customer.",
        "This is fantastic, works exactly as described.",
        "Great value for the price, will buy again.",
        "Wonderful experience from start to finish.",
        "The customer service was excellent and very responsive.",
        "I'm impressed with how well this works, five stars.",
        "Superb design and very easy to use.",
        "This made my life so much easier, love it!",
        "Terrible experience, would not recommend to anyone.",
        "Waste of money, broke after two days.",
        "Very disappointed with the quality, feels cheap.",
        "The customer service was rude and unhelpful.",
        "This does not work as advertised at all.",
        "Awful product, complete waste of time.",
        "I regret buying this, total disappointment.",
        "Poor build quality and it stopped working quickly.",
        "Not worth the price, very underwhelming.",
        "Horrible experience, will never buy again.",
        "It's okay, does the job but nothing special.",
        "Decent product overall, met basic expectations.",
        "Really happy with this, works perfectly every time.",
        "Not great, had several issues out of the box.",
        "Loved the packaging and how fast it arrived.",
        "This is the worst thing I've ever purchased.",
        "Absolutely fantastic, couldn't be happier.",
        "The instructions were confusing and unhelpful.",
        "Excellent build quality and great attention to detail.",
        "I would not recommend this to a friend.",
    ],
    "label": [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 0, 1, 0, 1, 0, 1, 0,
    ],
}

df = pd.DataFrame(data)
print(f"Loaded {len(df)} labeled examples "
      f"({df['label'].sum()} positive, {len(df) - df['label'].sum()} negative)")

# -----------------------------
# 2. Split into train/test sets
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
)

# -----------------------------
# 3. Vectorize text (TF-IDF)
# -----------------------------
# TF-IDF turns each sentence into a vector of word-importance scores,
# so the model can work with numbers instead of raw text.
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 4. Train the model
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# -----------------------------
# 5. Evaluate
# -----------------------------
y_pred = model.predict(X_test_vec)
print("\n--- Evaluation on held-out test set ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["negative", "positive"]))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 6. Save the trained model + vectorizer for reuse
# -----------------------------
joblib.dump(model, "model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")
print("\nSaved model.joblib and vectorizer.joblib — run predict.py to try it out.")
