# Spam Emails Classifier

A beginner-friendly machine learning web app that estimates whether a pasted message looks like **spam** or **not spam (ham)**.

The classifier is trained on the public **UCI SMS Spam Collection**. SMS texts are used as a **demonstration dataset**, not as a real inbox of emails. SMS spam and email spam share some wording patterns, but this is a teaching project, not a production email security filter.

## Project objectives

- Clean and vectorize short text with a shared NLP preprocessing pipeline.
- Train a Multinomial Naive Bayes model with TF-IDF features.
- Report real test-set metrics (accuracy, precision, recall, F1, confusion matrix).
- Serve predictions through a Flask UI.
- Store prediction history in SQLite.

## Technologies used

- Python 3
- pandas, NumPy, scikit-learn, Joblib
- TF-IDF vectorization
- Multinomial Naive Bayes
- Flask, HTML5, CSS3, JavaScript
- SQLite

## Machine learning workflow

1. Load `spam.csv` (downloaded automatically from UCI if missing).
2. Validate `label` and `message` columns (`ham` / `spam`).
3. Clean text: lowercase, strip URLs and email addresses, keep letters, collapse spaces.
4. Split 80/20 with stratification.
5. Fit a TF-IDF vectorizer (`1–2` grams, English stop words) on the training split only.
6. Train Multinomial Naive Bayes.
7. Evaluate on the held-out test set and print metrics.
8. Save `model/spam_model.pkl` and `model/vectorizer.pkl`.
9. The Flask app loads those artifacts for live predictions using the **same** `clean_text()` function.

## Folder structure

```
Spam-Emails-Classifier/
├── app.py
├── train_model.py
├── predict.py
├── preprocess.py
├── requirements.txt
├── README.md
├── spam.csv
├── model/
│   ├── .gitkeep
│   ├── spam_model.pkl
│   └── vectorizer.pkl
├── database/
│   ├── __init__.py
│   ├── history_store.py
│   └── history.db
├── templates/
│   ├── index.html
│   ├── about.html
│   └── history.html
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── script.js
```

## Installation

Use Python 3.10 or newer.

```bash
cd "C:\Users\Rahul Sura\OneDrive\Desktop\Spam-Email Classifier"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the venv with `source .venv/bin/activate`.

## Train the model

```bash
python train_model.py
```

This downloads the UCI SMS Spam Collection into `spam.csv` if the file is not already present, prints evaluation metrics, and writes the Joblib files under `model/`.

## Run the Flask application

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser.

## How to use the application

1. Open **Home** and paste a message into the text area.
2. Click **Check Email**.
3. Read the predicted class, model confidence, and explanation.
4. Open **History** to review saved predictions or clear them.
5. Open **About** for a short explanation of spam, ML, NLP, TF-IDF, and Naive Bayes.

Empty submissions are rejected. If the model files are missing, the UI explains that you need to run `python train_model.py` first.

Model confidence is the class probability estimated by Naive Bayes. It is **not** a guaranteed probability that the prediction is correct.

## Future improvements

- Train on a labeled email corpus (Enron, SpamAssassin) in addition to SMS.
- Add character n-grams, URL/domain features, and header fields.
- Calibrate probabilities and expose precision-recall trade-offs.
- Add authentication and per-user history.
- Containerize the app for deployment.
