"""Inference utilities for the exported TF-IDF + Logistic Regression model."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.json"


def preprocess_text(text: str) -> str:
    """Apply exactly the same cleaning steps used before model training."""
    if not isinstance(text, str):
        text = str(text or "")
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)  # remove HTML tags
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class SentimentPredictor:
    """Loads the exported JSON once and predicts without retraining."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model JSON not found: {self.model_path}. "
                "Place sentiment_model.json inside the models folder."
            )

        with self.model_path.open("r", encoding="utf-8") as file:
            self.model = json.load(file)

        if self.model.get("model_type") != "LogisticRegression":
            raise ValueError("Unsupported model_type in JSON.")
        if self.model.get("vectorizer_type") != "TfidfVectorizer":
            raise ValueError("Unsupported vectorizer_type in JSON.")

        config = self.model["vectorizer_config"]
        self.vectorizer = TfidfVectorizer(
            vocabulary=self.model["vocabulary"],
            lowercase=config["lowercase"],
            token_pattern=config["token_pattern"],
            ngram_range=tuple(config["ngram_range"]),
            use_idf=config["use_idf"],
            smooth_idf=config["smooth_idf"],
            sublinear_tf=config["sublinear_tf"],
            norm=config["norm"],
        )
        # Initialize scikit-learn internals, then replace the temporary IDF
        # values with the exact IDF weights exported from training.
        self.vectorizer.fit(["temporary initialization text"])
        self.vectorizer._tfidf.idf_ = np.asarray(self.model["idf"], dtype=float)

        self.coefficients = np.asarray(self.model["coefficients"], dtype=float)
        self.intercept = np.asarray(self.model["intercept"], dtype=float)
        self.classes = list(self.model["classes"])

        feature_count = len(self.model["vocabulary"])
        if len(self.model["idf"]) != feature_count:
            raise ValueError("Vocabulary and IDF lengths do not match.")
        if self.coefficients.shape != (len(self.classes), feature_count):
            raise ValueError("Coefficient dimensions do not match classes/vocabulary.")
        if self.intercept.shape != (len(self.classes),):
            raise ValueError("Intercept dimensions do not match classes.")

    def predict_one(self, review: str) -> dict:
        if not isinstance(review, str) or not review.strip():
            raise ValueError("Please enter a non-empty review.")

        cleaned = preprocess_text(review)
        if not cleaned:
            raise ValueError("The review contains no usable text after cleaning.")

        features = self.vectorizer.transform([cleaned])
        scores = features @ self.coefficients.T + self.intercept
        scores = np.asarray(scores).reshape(-1)

        # Stable softmax scores. These are indicative scores, not calibrated probabilities.
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / exp_scores.sum()
        best_index = int(np.argmax(probabilities))

        return {
            "review": review,
            "cleaned_review": cleaned,
            "sentiment": self.classes[best_index],
            "score": float(probabilities[best_index]),
            "scores": {
                label: float(probabilities[index])
                for index, label in enumerate(self.classes)
            },
        }

    def predict_many(self, reviews: Iterable[str]) -> list[dict]:
        results = []
        for index, review in enumerate(reviews):
            try:
                results.append({"row": index + 1, **self.predict_one(str(review) if review is not None else "")})
            except ValueError as error:
                results.append({
                    "row": index + 1,
                    "review": "" if review is None else str(review),
                    "sentiment": "Invalid",
                    "score": None,
                    "error": str(error),
                })
        return results
