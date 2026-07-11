# Sentiment Classifier (NLP + Scikit-learn)

A small, from-scratch text classification project that predicts whether a
piece of text expresses **positive** or **negative** sentiment, using
TF-IDF vectorization and Logistic Regression.

## Why I built this

I wanted a small, understandable project to demonstrate the ML/NLP
fundamentals from my IBM SkillsBuild coursework (Supervised Learning,
NLP, AI Applications) in actual working code, rather than just listing
them on a resume.

## How it works

1. **`train.py`** — loads a small labeled dataset of example sentences,
   splits it into training/test sets, converts the text into numeric
   features using **TF-IDF** (term frequency–inverse document frequency),
   and trains a **Logistic Regression** classifier on those features.
   It then evaluates accuracy on held-out test data and saves the
   trained model to disk.
2. **`predict.py`** — loads the saved model and classifies new,
   unseen sentences as positive or negative, with a confidence score.

## Running it

```bash
pip install -r requirements.txt
python train.py       # trains the model and prints accuracy
python predict.py "I really enjoyed using this product"
```

## Known limitation (and what I'd improve next)

The demo dataset here is intentionally tiny (30 hand-written example
sentences) so the code is easy to read end-to-end. With so little
data, accuracy on the held-out test set is low and not representative
of a production model — this project is meant to demonstrate the
**pipeline and workflow**, not a benchmark-quality classifier.

Next steps to make this production-grade:
- Swap in a real, larger labeled dataset (e.g. the IMDB Movie Reviews
  dataset or Sentiment140 on Kaggle — thousands of labeled examples)
- Try additional models (Naive Bayes, SVM) and compare performance
- Add cross-validation instead of a single train/test split
- Experiment with word embeddings (Word2Vec, GloVe) or a transformer
  model instead of TF-IDF for richer text representation

## What I learned

- How raw text gets turned into numeric features a model can learn from
- How to structure a simple, reproducible ML pipeline (load → split →
  vectorize → train → evaluate → save)
- Why small datasets lead to unreliable models, and what "held-out test
  set" evaluation actually protects against
