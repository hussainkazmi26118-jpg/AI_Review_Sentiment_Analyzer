# AI Review Sentiment Analyzer

A classroom NLP project that predicts **Positive**, **Negative**, or **Neutral** sentiment for a single review or a CSV of reviews.

## Features
- Single-review prediction
- Bulk CSV prediction and CSV download
- Session analytics (counts, pie chart, bar chart)
- Exported TF-IDF + Logistic Regression model loaded from JSON
- No model retraining when the Streamlit app runs

## Important dataset limitation
The supplied `kalki_movie_reviews.csv` contains 5,000 rows, but only **25 unique review texts**. Exact duplicate reviews were removed before the train/test split to avoid leakage. The unique review class distribution is highly imbalanced: 2 Negative, 3 Neutral, and 20 Positive. The small test split contains only 10 examples (1 Negative, 1 Neutral, 8 Positive); the observed accuracy is not a reliable estimate of real-world performance. More unique and balanced labeled reviews are strongly recommended before using this as a dependable sentiment system.

## Project structure
```text
AI_Review_Sentiment_Analyzer/
├── backend/
│   ├── __init__.py
│   └── predictor.py
├── data/
│   ├── kalki_movie_reviews.csv
│   └── cleaned_unique_reviews.csv
├── frontend/
│   ├── __init__.py
│   └── app.py
├── models/
│   └── sentiment_model.json
├── training/
│   └── colab_training.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Requirements
Use Python 3.10, 3.11, or 3.12. Avoid very new Python versions until all scientific packages publish compatible wheels.

## Run in VS Code
1. Extract the ZIP.
2. Open the extracted `AI_Review_Sentiment_Analyzer` folder in VS Code.
3. Open Terminal in VS Code.
4. Create a virtual environment:
   - Windows: `py -3.11 -m venv .venv`
   - macOS/Linux: `python3 -m venv .venv`
5. Activate it:
   - Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
   - Windows CMD: `.venv\Scripts\activate.bat`
   - macOS/Linux: `source .venv/bin/activate`
6. Install dependencies: `python -m pip install --upgrade pip` then `pip install -r requirements.txt`
7. Start the website from the project root:
   `python -m streamlit run frontend/app.py`

The browser will open the Streamlit app. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Model details
- Text column: `Comments`
- Rating column: `Ratings`
- Rating mapping: 1–4 Negative, 5–6 Neutral, 7–10 Positive
- Duplicate exact review texts removed before splitting
- TF-IDF: unigrams and bigrams, L2 normalization
- Classifier: Logistic Regression with balanced class weights
- Final JSON model trained on all 25 unique review texts
- Evaluation used a stratified 60/40 holdout of unique reviews, then the final model was refit on all unique reviews.

The displayed softmax score is an indicative model score, **not a calibrated probability**.

## Colab training
`training/colab_training.py` is provided as a reproducible Google Colab script. Upload the same CSV in Colab and run its cells to regenerate a model JSON. Do not run training from the Streamlit app.

## Troubleshooting
- `ModuleNotFoundError`: activate `.venv` and run `pip install -r requirements.txt`.
- Model file missing: confirm `models/sentiment_model.json` exists.
- Port in use: run `python -m streamlit run frontend/app.py --server.port 8502`.
- PowerShell activation blocked: run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## Dataset
The included dataset was supplied for this project as `kalki_movie_reviews.csv`. The original source should be credited in classroom submission: https://www.kaggle.com/datasets/sudarsan27/sentimental-analysis-movie-review
