# Google Colab training script
# Upload the provided CSV when prompted. This script exports sentiment_model.json.
# Run in Google Colab, not from the Streamlit application.

import html
import json
import re
from google.colab import files
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

uploaded = files.upload()
csv_name = next((name for name in uploaded if name.lower().endswith(".csv")), None)
if csv_name is None:
    raise ValueError("Please upload a CSV file.")

df = pd.read_csv(csv_name)
required = {"Comments", "Ratings"}
if not required.issubset(df.columns):
    raise ValueError(f"CSV must contain columns {sorted(required)}. Found: {list(df.columns)}")

def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

data = df[["Comments", "Ratings"]].copy()
data["Comments"] = data["Comments"].fillna("").astype(str).str.strip()
data["Ratings"] = pd.to_numeric(data["Ratings"], errors="coerce")
data = data[(data["Comments"] != "") & data["Ratings"].between(1, 10)]
data = data.drop_duplicates(subset=["Comments"]).copy()
data["Sentiment"] = pd.cut(
    data["Ratings"], bins=[0, 4, 6, 10],
    labels=["Negative", "Neutral", "Positive"], include_lowest=True
)
data = data.dropna(subset=["Sentiment"])
data["cleaned_review"] = data["Comments"].map(clean_text)

print("Original rows:", len(df))
print("Unique reviews after deduplication:", len(data))
print("Class distribution:")
print(data["Sentiment"].value_counts())

X = data["cleaned_review"]
y = data["Sentiment"].astype(str)
if y.value_counts().min() < 2:
    raise ValueError("At least two unique examples per class are needed for stratified evaluation.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
eval_vectorizer = TfidfVectorizer(
    max_features=5000, lowercase=True, token_pattern=r"(?u)\b\w\w+\b",
    ngram_range=(1, 2), use_idf=True, smooth_idf=True,
    sublinear_tf=False, norm="l2"
)
X_train_vec = eval_vectorizer.fit_transform(X_train)
X_test_vec = eval_vectorizer.transform(X_test)
eval_model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
eval_model.fit(X_train_vec, y_train)
test_predictions = eval_model.predict(X_test_vec)

print("Holdout accuracy:", accuracy_score(y_test, test_predictions))
print(classification_report(y_test, test_predictions, zero_division=0))
print("Confusion matrix (Negative, Neutral, Positive):")
print(confusion_matrix(y_test, test_predictions, labels=["Negative", "Neutral", "Positive"]))

# Fit the final deployment model on all unique reviews after evaluation.
vectorizer = TfidfVectorizer(
    max_features=5000, lowercase=True, token_pattern=r"(?u)\b\w\w+\b",
    ngram_range=(1, 2), use_idf=True, smooth_idf=True,
    sublinear_tf=False, norm="l2"
)
X_all = vectorizer.fit_transform(X)
model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
model.fit(X_all, y)

# Evaluate data and metadata are stored in the model JSON for transparency.
report = classification_report(
    y_test, test_predictions, labels=["Negative", "Neutral", "Positive"],
    output_dict=True, zero_division=0
)
payload = {
    "model_type": "LogisticRegression",
    "vectorizer_type": "TfidfVectorizer",
    "vocabulary": {str(k): int(v) for k, v in vectorizer.vocabulary_.items()},
    "idf": [float(v) for v in vectorizer.idf_],
    "coefficients": [[float(v) for v in row] for row in model.coef_],
    "intercept": [float(v) for v in model.intercept_],
    "classes": [str(c) for c in model.classes_],
    "vectorizer_config": {
        "max_features": 5000, "lowercase": True,
        "token_pattern": r"(?u)\b\w\w+\b", "ngram_range": [1, 2],
        "use_idf": True, "smooth_idf": True, "sublinear_tf": False, "norm": "l2"
    },
    "preprocessing": {
        "lowercase": True, "remove_html": True,
        "remove_special_characters": True, "remove_extra_spaces": True,
        "note": "Inference must use the same clean_text function."
    },
    "training_metadata": {
        "source_file": csv_name, "text_column": "Comments", "rating_column": "Ratings",
        "rating_to_sentiment": {"1-4": "Negative", "5-6": "Neutral", "7-10": "Positive"},
        "original_rows": int(len(df)), "unique_reviews_after_deduplication": int(len(data)),
        "duplicate_reviews_removed": int(len(df) - len(data)),
        "training_rows_final_model": int(len(data)),
        "classes": {str(k): int(v) for k, v in y.value_counts().to_dict().items()},
        "evaluation": {
            "method": "Stratified 60/40 holdout on unique review texts; final model refit on all unique texts.",
            "test_rows": int(len(y_test)), "accuracy": float(accuracy_score(y_test, test_predictions)),
            "classification_report": report,
            "confusion_matrix_labels": ["Negative", "Neutral", "Positive"],
            "confusion_matrix": confusion_matrix(
                y_test, test_predictions, labels=["Negative", "Neutral", "Positive"]
            ).tolist(),
            "warning": "Small and imbalanced unique dataset; metrics are unstable."
        }
    }
}
with open("sentiment_model.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
files.download("sentiment_model.json")
