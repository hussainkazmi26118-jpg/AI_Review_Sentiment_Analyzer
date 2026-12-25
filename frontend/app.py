from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.predictor import SentimentPredictor

st.set_page_config(page_title="AI Review Sentiment Analyzer", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.main {background-color: #f7f8fc;}
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#172554,#2563eb); color: white;}
.hero h1 {color: white; margin-bottom: .35rem;}
.small-note {color: #64748b; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    return SentimentPredictor()

try:
    predictor = load_predictor()
except Exception as exc:
    st.error(f"Model could not be loaded: {exc}")
    st.info("Check that models/sentiment_model.json exists and is valid.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

st.markdown("""
<div class="hero">
  <h1>🎬 AI Review Sentiment Analyzer</h1>
  <p>Analyze a movie or customer review as Positive, Negative, or Neutral.</p>
</div>
""", unsafe_allow_html=True)
st.write("")

page = st.sidebar.radio("Navigation", ["Home", "Single Review", "Bulk CSV Analysis", "Analytics", "About"])

def sentiment_color(label):
    return {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}.get(label, "⚪")

if page == "Home":
    st.subheader("Project dashboard")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model", "TF-IDF + Logistic Regression")
    c2.metric("Classes", "3")
    c3.metric("Vocabulary size", f"{len(predictor.model['vocabulary']):,}")
    st.markdown("### What you can do")
    st.markdown("- Analyze one review at a time.\n- Upload a CSV and select its review column.\n- Download a CSV containing predictions and score columns.\n- View analytics for reviews analyzed during this session.")
    st.warning("Dataset limitation: the supplied CSV has 5,000 rows but only 25 unique reviews. The model is technically integrated, but its predictions may not generalize reliably. More unique, balanced labeled reviews are needed.")
    st.caption("The displayed model score is a softmax score, not a calibrated probability.")

elif page == "Single Review":
    st.subheader("Analyze a single review")
    review = st.text_area("Enter your review", height=180, placeholder="Write or paste a movie review here...")
    if st.button("Analyze Review", type="primary"):
        if not review.strip():
            st.warning("Please enter a review first.")
        else:
            try:
                result = predictor.predict_one(review)
                st.session_state.history.append(result)
                st.markdown(f"### {sentiment_color(result['sentiment'])} {result['sentiment']}")
                st.metric("Model score (not calibrated)", f"{result['score']:.1%}")
                score_df = pd.DataFrame({"Sentiment": list(result["scores"].keys()), "Score": list(result["scores"].values())})
                st.bar_chart(score_df.set_index("Sentiment"))
            except Exception as exc:
                st.error(f"Could not analyze this review: {exc}")

elif page == "Bulk CSV Analysis":
    st.subheader("Analyze reviews from a CSV file")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            try:
                input_df = pd.read_csv(uploaded)
            except UnicodeDecodeError:
                uploaded.seek(0)
                input_df = pd.read_csv(uploaded, encoding="latin-1")
            if input_df.empty:
                st.warning("The CSV file has no rows.")
            else:
                st.write("Preview", input_df.head())
                text_columns = [str(c) for c in input_df.columns]
                selected_column = st.selectbox("Select the review text column", text_columns)
                if st.button("Analyze CSV", type="primary"):
                    results = predictor.predict_many(input_df[selected_column].fillna("").astype(str).tolist())
                    result_df = input_df.copy()
                    result_df["Predicted_Sentiment"] = [r["sentiment"] for r in results]
                    result_df["Model_Score"] = [r["score"] for r in results]
                    for label in ["Negative", "Neutral", "Positive"]:
                        result_df[f"{label}_Score"] = [
                            r.get("scores", {}).get(label) if r.get("scores") else None for r in results
                        ]
                    st.session_state.last_bulk = result_df
                    st.session_state.history.extend([
                        {"sentiment": r["sentiment"], "score": r.get("score")}
                        for r in results if r["sentiment"] != "Invalid"
                    ])
                    st.success(f"Finished. {len(result_df)} rows processed.")
                    st.dataframe(result_df, use_container_width=True)
                    csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("Download predictions CSV", csv_bytes, "sentiment_predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Could not read or analyze the CSV: {exc}")
    if "last_bulk" in st.session_state:
        st.caption("Most recent bulk analysis is available above after you upload the file again.")

elif page == "Analytics":
    st.subheader("Session analytics")
    valid = [r for r in st.session_state.history if r.get("sentiment") in ["Positive", "Negative", "Neutral"]]
    if not valid:
        st.info("No reviews have been analyzed in this session yet.")
    else:
        counts = pd.Series([r["sentiment"] for r in valid]).value_counts().reindex(
            ["Positive", "Negative", "Neutral"], fill_value=0
        )
        a, b, c, d = st.columns(4)
        a.metric("Total analyzed", len(valid))
        b.metric("Positive", int(counts["Positive"]))
        c.metric("Negative", int(counts["Negative"]))
        d.metric("Neutral", int(counts["Neutral"]))
        left, right = st.columns(2)
        with left:
            st.markdown("**Sentiment distribution**")
            fig, ax = plt.subplots()
            nonzero = counts[counts > 0]
            ax.pie(nonzero.values, labels=nonzero.index, autopct="%1.1f%%", startangle=90)
            ax.axis("equal")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.markdown("**Sentiment comparison**")
            st.bar_chart(counts)
        st.caption("Analytics are kept only in the current Streamlit session.")

elif page == "About":
    st.subheader("About this project")
    st.write("This classroom project uses a TF-IDF text representation and a Logistic Regression classifier. The exported JSON contains the vocabulary, IDF weights, coefficients, intercept, class labels, and preprocessing configuration.")
    st.write("The model is loaded for inference; the Streamlit application does not retrain it.")
    st.warning("The provided dataset contains 25 unique review texts after duplicate removal. Evaluation metrics on such a small dataset are unstable and should not be treated as production-level performance.")
