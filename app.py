"""Flask web application for the Spam Emails Classifier."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

from database import clear_history, fetch_history, init_db, save_prediction
from predict import ModelNotFoundError, model_files_exist, predict_message

BASE_DIR = Path(__file__).resolve().parent
MAX_MESSAGE_LENGTH = 8000

app = Flask(__name__)
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response
app.secret_key = "dev-only-spam-classifier-key"

# Create database/history.db as soon as the application loads (Flask, gunicorn, tests).
init_db()


@app.context_processor
def inject_globals():
    return {
        "model_ready": model_files_exist(),
        "max_message_length": MAX_MESSAGE_LENGTH,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/history")
def history():
    records = fetch_history()
    return render_template("history.html", records=records)


@app.route("/history/clear", methods=["POST"])
def history_clear():
    clear_history()
    flash("Prediction history has been cleared.", "success")
    return redirect(url_for("history"))


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    email_text = (payload.get("email_text") or request.form.get("email_text") or "").strip()

    if not email_text:
        return jsonify({"ok": False, "error": "Please paste an email message before checking."}), 400

    if len(email_text) > MAX_MESSAGE_LENGTH:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"Message is too long. Keep it under {MAX_MESSAGE_LENGTH} characters.",
                }
            ),
            400,
        )

    try:
        result = predict_message(email_text)
    except ModelNotFoundError as error:
        return jsonify({"ok": False, "error": str(error)}), 503
    except ValueError as error:
        return jsonify({"ok": False, "error": str(error)}), 400
    except Exception:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Prediction failed unexpectedly. Check the server logs and retrain if needed.",
                }
            ),
            500,
        )

    save_prediction(email_text, result["label"], result["confidence"])
    return jsonify({"ok": True, **result})


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=True)
