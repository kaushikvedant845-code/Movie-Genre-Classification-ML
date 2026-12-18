"""Optional Streamlit interface. Run: python -m streamlit run app.py"""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "best_movie_genre_model.joblib"
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"

st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬", layout="wide")
st.title("Movie Genre Classification")
st.caption("Predict a movie genre from its title and plot description.")

if not MODEL.exists():
    st.warning("Model is not trained yet. Run `python train_model.py` in the project terminal first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL)

model = load_model()
tab1, tab2, tab3 = st.tabs(["Genre Prediction", "Model Evaluation", "Dataset Insights"])
with tab1:
    title = st.text_input("Movie title")
    description = st.text_area("Movie plot / description", height=180)
    if st.button("Predict Genre", type="primary"):
        if not title.strip() and not description.strip():
            st.error("Enter a movie title or description.")
        else:
            text = title + " " + description
            genre = model.predict([text])[0]
            st.success(f"Predicted Genre: {str(genre).upper()}")
            clf = model.named_steps["classifier"]
            if hasattr(clf, "decision_function"):
                scores = clf.decision_function(model.named_steps["tfidf"].transform([text]))
                if scores.ndim == 2:
                    import numpy as np
                    shifted = scores[0] - scores[0].max()
                    vals = np.exp(shifted) / np.exp(shifted).sum()
                    top = np.argsort(vals)[-5:][::-1]
                    st.subheader("Top matching genres (relative model scores)")
                    st.bar_chart(pd.Series(vals[top], index=clf.classes_[top]))
                    st.caption("Relative scores are not calibrated probabilities.")
            elif hasattr(clf, "predict_proba"):
                import numpy as np
                vals = clf.predict_proba(model.named_steps["tfidf"].transform([text]))[0]
                top = np.argsort(vals)[-5:][::-1]
                st.bar_chart(pd.Series(vals[top], index=clf.classes_[top]))
with tab2:
    metrics_file = RESULTS / "metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Best Model", m["best_model"])
        c2.metric("Accuracy", f'{m["accuracy"]:.2%}')
        c3.metric("Macro F1", f'{m["macro_f1"]:.2%}')
        st.write("Precision:", f'{m["macro_precision"]:.2%}',
                 "| Recall:", f'{m["macro_recall"]:.2%}')
    comp = RESULTS / "model_comparison.csv"
    if comp.exists():
        st.subheader("Model Comparison")
        st.dataframe(pd.read_csv(comp), use_container_width=True)
    report = RESULTS / "classification_report.txt"
    if report.exists():
        with st.expander("Classification report"):
            st.code(report.read_text(encoding="utf-8"))
    for filename, label in [("model_comparison.png", "Model comparison"),
                            ("confusion_matrix.png", "Confusion matrix")]:
        if (PLOTS / filename).exists():
            st.subheader(label)
            st.image(str(PLOTS / filename), use_container_width=True)
with tab3:
    if (PLOTS / "genre_distribution.png").exists():
        st.subheader("Genre Distribution")
        st.image(str(PLOTS / "genre_distribution.png"), use_container_width=True)
    st.info("Training dataset contains 27 movie genre classes. See data/description.txt for source format.")
