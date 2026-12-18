"""
Movie Genre Classification - model training and evaluation
Dataset format: ID ::: TITLE ::: GENRE ::: DESCRIPTION
Run: python train_model.py
"""
from pathlib import Path
import re
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "train_data.txt"
MODELS = ROOT / "models"
PLOTS = ROOT / "plots"
RESULTS = ROOT / "results"
for folder in (MODELS, PLOTS, RESULTS):
    folder.mkdir(exist_ok=True)

def read_dataset(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ::: ", 3)
            if len(parts) == 4:
                _, title, genre, description = parts
                rows.append((title.strip(), genre.strip().lower(), description.strip()))
    if not rows:
        raise ValueError("No valid rows found. Check data/train_data.txt format.")
    df = pd.DataFrame(rows, columns=["title", "genre", "description"])
    df["text"] = (df["title"].fillna("") + " " + df["description"].fillna("")).str.strip()
    df = df[df["text"].str.len() > 0].drop_duplicates(subset=["text", "genre"])
    return df

def main():
    print("=" * 68)
    print("MOVIE GENRE CLASSIFICATION - TRAINING & ANALYSIS")
    print("=" * 68)
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset missing: {DATA}")
    df = read_dataset(DATA)
    print(f"\nDataset shape: {df.shape}")
    print(f"Unique genres: {df['genre'].nunique()}")
    print("\nGenre distribution:")
    print(df["genre"].value_counts().to_string())

    counts = df["genre"].value_counts().sort_values(ascending=True)
    plt.figure(figsize=(10, 8))
    counts.plot(kind="barh")
    plt.title("Movie Genre Distribution")
    plt.xlabel("Number of movies")
    plt.tight_layout()
    plt.savefig(PLOTS / "genre_distribution.png", dpi=160)
    plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["genre"], test_size=0.20, random_state=42, stratify=df["genre"]
    )
    print(f"\nTraining rows: {len(X_train):,} | Validation rows: {len(X_test):,}")
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", stop_words="english",
        ngram_range=(1, 2), max_features=100000, min_df=2,
        max_df=0.95, sublinear_tf=True
    )
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.35),
        "Logistic Regression": LogisticRegression(
            max_iter=700, C=4.0, class_weight="balanced",
            solver="lbfgs", n_jobs=-1
        ),
        "Linear SVM": LinearSVC(C=1.2, class_weight="balanced")
    }
    rows, fitted = [], {}
    for name, classifier in models.items():
        print(f"\nTraining {name} ...")
        pipe = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="macro", zero_division=0
        )
        accuracy = accuracy_score(y_test, pred)
        rows.append({
            "Model": name, "Accuracy": accuracy,
            "Macro_Precision": precision, "Macro_Recall": recall, "Macro_F1": f1
        })
        fitted[name] = pipe
        print(f"Accuracy: {accuracy:.4f} | Macro F1: {f1:.4f}")

    comparison = pd.DataFrame(rows).sort_values("Macro_F1", ascending=False)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["Model"]
    best_model = fitted[best_name]
    joblib.dump(best_model, MODELS / "best_movie_genre_model.joblib")
    joblib.dump(fitted, MODELS / "all_movie_genre_models.joblib")
    y_pred = best_model.predict(X_test)

    report = classification_report(y_test, y_pred, zero_division=0)
    (RESULTS / "classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_)
    # Large 27-class matrix is saved at readable size.
    fig, ax = plt.subplots(figsize=(15, 13))
    ConfusionMatrixDisplay(cm, display_labels=best_model.classes_).plot(
        ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(PLOTS / "confusion_matrix.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    comparison.set_index("Model")[["Accuracy", "Macro_F1"]].plot(kind="bar")
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS / "model_comparison.png", dpi=160)
    plt.close()

    # Top TF-IDF terms for linear SVM / logistic regression.
    clf = best_model.named_steps["classifier"]
    vec = best_model.named_steps["tfidf"]
    if hasattr(clf, "coef_"):
        feature_names = np.array(vec.get_feature_names_out())
        importance = np.mean(np.abs(clf.coef_), axis=0)
        top_idx = np.argsort(importance)[-30:][::-1]
        pd.DataFrame({
            "Feature": feature_names[top_idx],
            "Mean_Absolute_Weight": importance[top_idx]
        }).to_csv(RESULTS / "top_text_features.csv", index=False)

    metrics = {
        "best_model": best_name,
        "validation_rows": int(len(y_test)),
        "number_of_genres": int(df["genre"].nunique()),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )[0]),
        "macro_recall": float(precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )[1]),
        "macro_f1": float(precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )[2]),
        "model_comparison": comparison.to_dict(orient="records")
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print("\nClassification report saved.")
    print("Graphs saved in plots/ and reports in results/.")
    print("\nTRAINING COMPLETED SUCCESSFULLY.")

if __name__ == "__main__":
    main()
