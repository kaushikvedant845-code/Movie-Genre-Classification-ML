"""Streamlit dashboard for Movie Genre Classification."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_movie_genre_model.joblib"
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"

st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬", layout="wide")
st.title("🎬 Movie Genre Classification")
st.caption("Classify a movie from its title and plot synopsis using TF-IDF and machine learning.")

if not MODEL_PATH.exists():
    st.warning("The trained model is not available yet. Add data/train_data.txt and run python train_model.py first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
tab_predict, tab_eval, tab_data = st.tabs(["🎞️ Genre Prediction", "📊 Model Evaluation", "📚 Dataset Insights"])

with tab_predict:
    st.subheader("Predict a movie genre")
    title = st.text_input("Movie title", placeholder="e.g. The Dark Knight")
    description = st.text_area("Movie plot / synopsis", height=180, placeholder="Describe the main story, characters, and events...")
    if st.button("Predict Genre", type="primary"):
        if not title.strip() and not description.strip():
            st.error("Enter a movie title or plot description.")
        else:
            text = f"{title.strip()} {description.strip()}".strip()
            predicted = str(model.predict([text])[0])
            st.success(f"Predicted genre: **{predicted.upper()}**")
            clf = model.named_steps["classifier"]
            if hasattr(clf, "predict_proba"):
                scores = model.predict_proba([text])[0]
                classes = clf.classes_
                top = np.argsort(scores)[::-1][:5]
                score_label = "Model probability"
                values = scores[top]
            else:
                raw_scores = model.decision_function([text])[0]
                shifted = raw_scores - np.max(raw_scores)
                relative = np.exp(shifted) / np.exp(shifted).sum()
                classes = clf.classes_
                top = np.argsort(relative)[::-1][:5]
                score_label = "Relative decision score (not calibrated probability)"
                values = relative[top]
            st.subheader("Top matching genres")
            score_df = pd.DataFrame({"Genre": classes[top], score_label: values})
            st.dataframe(score_df, use_container_width=True, hide_index=True)
            st.bar_chart(score_df.set_index("Genre"))
            st.caption("A single-label text model makes an estimate from the supplied wording; official films may have multiple genres.")

with tab_eval:
    metrics_file = RESULTS / "metrics.json"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected model", metrics["best_model"])
        c2.metric("Validation accuracy", f'{metrics["accuracy"]:.2%}')
        c3.metric("Macro F1", f'{metrics["macro_f1"]:.2%}')
        c4, c5 = st.columns(2)
        c4.metric("Macro precision", f'{metrics["macro_precision"]:.2%}')
        c5.metric("Macro recall", f'{metrics["macro_recall"]:.2%}')
    comparison = RESULTS / "model_comparison.csv"
    if comparison.exists():
        st.subheader("Classifier comparison")
        st.dataframe(pd.read_csv(comparison), use_container_width=True, hide_index=True)
    for filename, title_text in [
        ("model_comparison.png", "Model comparison"),
        ("confusion_matrix.png", "Confusion matrix")
    ]:
        if (PLOTS / filename).exists():
            st.subheader(title_text)
            st.image(str(PLOTS / filename), use_container_width=True)
    report = RESULTS / "classification_report.txt"
    if report.exists():
        with st.expander("Detailed classification report"):
            st.text(report.read_text(encoding="utf-8"))

with tab_data:
    if (PLOTS / "genre_distribution.png").exists():
        st.subheader("Training dataset: genre distribution")
        st.image(str(PLOTS / "genre_distribution.png"), use_container_width=True)
    st.info("The dataset contains 27 genre classes. See README.md and data/README.md for dataset setup and format.")
