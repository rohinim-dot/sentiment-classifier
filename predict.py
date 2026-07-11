"""
Sentiment Classifier — Prediction Script
------------------------------------------
Loads the trained model and lets you classify new sentences.
Run train.py first to generate model.joblib and vectorizer.joblib.
"""

import joblib
import sys

model = joblib.load("model.joblib")
vectorizer = joblib.load("vectorizer.joblib")


def predict_sentiment(text: str) -> tuple[str, float]:
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    confidence = model.predict_proba(vec).max()
    label = "positive" if prediction == 1 else "negative"
    return label, confidence


if __name__ == "__main__":
    # A few example sentences to test the model on
    examples = [
        "This exceeded all my expectations, truly wonderful!",
        "I want a refund, this was a complete waste of money.",
        "It's fine, nothing special but it works.",
        "The support team went above and beyond to help me.",
    ]

    print("Testing model on example sentences:\n")
    for text in examples:
        label, confidence = predict_sentiment(text)
        print(f"  \"{text}\"\n  -> {label} (confidence: {confidence:.2f})\n")

    # Try your own sentence from the command line, e.g.:
    #   python predict.py "I really enjoyed using this"
    if len(sys.argv) > 1:
        custom_text = " ".join(sys.argv[1:])
        label, confidence = predict_sentiment(custom_text)
        print(f"Your input: \"{custom_text}\"")
        print(f"Prediction: {label} (confidence: {confidence:.2f})")
