"""
Load the trained spam classifier and score a single message.

Used by the Flask app and by command-line checks after training.
"""

from __future__ import annotations

from pathlib import Path

import joblib

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"

_model = None
_vectorizer = None


class ModelNotFoundError(FileNotFoundError):
    """Raised when the saved model or vectorizer is missing."""


def model_files_exist() -> bool:
    return MODEL_PATH.is_file() and VECTORIZER_PATH.is_file()


def load_artifacts(force: bool = False):
    """Load (or reload) the Joblib model and TF-IDF vectorizer."""
    global _model, _vectorizer

    if not force and _model is not None and _vectorizer is not None:
        return _model, _vectorizer

    if not model_files_exist():
        raise ModelNotFoundError(
            "Trained model files were not found. Run `python train_model.py` "
            "to train the classifier before making predictions."
        )

    _model = joblib.load(MODEL_PATH)
    _vectorizer = joblib.load(VECTORIZER_PATH)
    return _model, _vectorizer


def predict_message(raw_text: str) -> dict:
    """Return label, class probabilities, and a short explanation.

    The percentage is the model's estimated class probability from
    Multinomial Naive Bayes, not a guarantee that the prediction is correct.
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Email text cannot be empty.")

    model, vectorizer = load_artifacts()
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError(
            "The message contained no usable text after cleaning. "
            "Please paste the email body in words."
        )

    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    class_index = list(model.classes_).index(prediction)
    confidence = float(probabilities[class_index]) * 100.0

    is_spam = str(prediction).lower() == "spam"
    label = "SPAM EMAIL" if is_spam else "NOT SPAM EMAIL"

    if is_spam:
        explanation = (
            "The classifier found wording patterns that often appear in "
            "unsolicited promotional or phishing messages. Treat this as a "
            "model estimate, not proof that the sender is malicious."
        )
    else:
        explanation = (
            "The wording looks closer to ordinary personal or transactional "
            "messages in the training data. This is still a statistical "
            "estimate and can miss cleverly written spam."
        )

    return {
        "label": label,
        "is_spam": is_spam,
        "confidence": round(confidence, 2),
        "explanation": explanation,
        "raw_prediction": str(prediction),
    }


if __name__ == "__main__":
    import sys

    sample = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    if not sample:
        print('Usage: python predict.py "Your message here"')
        raise SystemExit(1)

    result = predict_message(sample)
    print(f"{result['label']} ({result['confidence']}% model confidence)")
    print(result["explanation"])
