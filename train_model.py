"""
Train a Multinomial Naive Bayes spam classifier on the UCI SMS Spam Collection.

This project uses SMS messages as a demonstration dataset. SMS spam and email
spam share many lexical cues (urgent offers, prize claims, shortened links),
but they are not the same domain. Treat the trained model as a teaching
example, not a production email filter.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "spam.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"

# Official UCI SMS Spam Collection archive (tab-separated: label, message).
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
)
# Public GitHub mirror used if the UCI archive is unreachable.
GITHUB_MIRROR_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)

REQUIRED_COLUMNS = {"label", "message"}


def _http_get(url: str, timeout: int = 60) -> bytes:
    request = Request(url, headers={"User-Agent": "SpamEmailsClassifier/1.0"})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def download_uci_dataset(destination: Path) -> Path:
    """Download the SMS Spam Collection and write spam.csv."""
    print("Dataset not found. Downloading the UCI SMS Spam Collection...")

    rows = None
    try:
        archive_bytes = _http_get(UCI_DATASET_URL)
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            member_name = next(
                name
                for name in archive.namelist()
                if name.lower().endswith("smsspamcollection")
                or name.lower().endswith(".txt")
            )
            with archive.open(member_name) as member:
                text = member.read().decode("latin-1")
        rows = [line.split("\t", 1) for line in text.splitlines() if line.strip()]
        print("Downloaded dataset from the UCI Machine Learning Repository.")
    except Exception as uci_error:
        print(f"UCI download failed ({uci_error}). Trying a public GitHub mirror...")
        text = _http_get(GITHUB_MIRROR_URL).decode("utf-8")
        rows = [line.split("\t", 1) for line in text.splitlines() if line.strip()]
        print("Downloaded dataset from the GitHub mirror.")

    frame = pd.DataFrame(rows, columns=["label", "message"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False, encoding="utf-8")
    print(f"Saved dataset to {destination}")
    return destination


def load_dataset(path: Path) -> pd.DataFrame:
    """Load and validate the spam dataset.

    Accepts either:
    - label, message
    - v1, v2 (common Kaggle export of the same UCI collection)
    - tab-separated files without a header
    """
    if not path.is_file():
        download_uci_dataset(path)

    try:
        frame = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        frame = pd.read_csv(path, encoding="latin-1")

    # Handle a raw TSV dump saved as spam.csv.
    if len(frame.columns) == 1:
        frame = pd.read_csv(path, sep="\t", header=None, names=["label", "message"])

    renamed = {column.lower().strip(): column for column in frame.columns}
    if "v1" in renamed and "v2" in renamed:
        frame = frame.rename(columns={renamed["v1"]: "label", renamed["v2"]: "message"})

    missing = REQUIRED_COLUMNS - {column.lower() for column in frame.columns}
    if missing:
        raise ValueError(
            f"Dataset at {path} is missing required columns {sorted(REQUIRED_COLUMNS)}. "
            f"Found: {list(frame.columns)}"
        )

    frame.columns = [column.lower() for column in frame.columns]
    frame = frame[["label", "message"]].copy()
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame["message"] = frame["message"].astype(str)
    frame = frame.dropna(subset=["message", "label"])
    frame = frame[frame["message"].str.strip() != ""]
    frame = frame[frame["label"].isin(["ham", "spam"])]
    frame = frame.drop_duplicates(subset=["message"]).reset_index(drop=True)

    if frame.empty:
        raise ValueError("The dataset has no usable ham/spam rows.")

    return frame


def train(random_state: int = 42) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    data = load_dataset(DATASET_PATH)
    print(f"Loaded {len(data)} unique messages from {DATASET_PATH.name}")
    print(data["label"].value_counts().to_string())
    print(
        "\nNote: this is the UCI SMS Spam Collection (SMS texts), used here as "
        "a demonstration dataset for an email-style classifier UI.\n"
    )

    data["clean_text"] = data["message"].map(clean_text)
    data = data[data["clean_text"].str.len() > 0].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        data["clean_text"],
        data["label"],
        test_size=0.20,
        random_state=random_state,
        stratify=data["label"],
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    model = MultinomialNB(alpha=0.1)
    model.fit(x_train_tfidf, y_train)

    y_pred = model.predict(x_test_tfidf)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="spam"),
        "recall": recall_score(y_test, y_pred, pos_label="spam"),
        "f1": f1_score(y_test, y_pred, pos_label="spam"),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=["ham", "spam"]).tolist(),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
    }

    print("Evaluation on the held-out test set (spam = positive class)")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")
    print("Confusion matrix [rows=true ham, spam; cols=pred ham, spam]:")
    print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the SMS/email spam classifier.")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    try:
        train(random_state=args.random_state)
    except Exception as error:
        print(f"Training failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
