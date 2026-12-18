"""Interactive movie genre prediction. Run: python predict_movie.py"""
from pathlib import Path
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_movie_genre_model.joblib"

def main():
    if not MODEL_PATH.exists():
        print("Trained model not found. Run: python train_model.py")
        return
    model = joblib.load(MODEL_PATH)
    print("=" * 62)
    print("MOVIE GENRE CLASSIFICATION - PREDICTION")
    print("=" * 62)
    print("Enter a movie title and plot description. Type q to quit.")
    while True:
        title = input("\nMovie title: ").strip()
        if title.lower() == "q":
            break
        description = input("Movie plot/description: ").strip()
        if description.lower() == "q":
            break
        if not title and not description:
            print("Please enter a title or description.")
            continue
        text = title + " " + description
        prediction = model.predict([text])[0]
        print("\n" + "-" * 50)
        print("PREDICTED GENRE:", str(prediction).upper())
        clf = model.named_steps["classifier"]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([text])[0]
            top = np.argsort(probs)[-3:][::-1]
            print("Top genre scores:")
            for i in top:
                print(f"  {model.classes_[i] if hasattr(model, 'classes_') else model.named_steps['classifier'].classes_[i]}: {probs[i]*100:.1f}%")
        elif hasattr(clf, "decision_function"):
            scores = clf.decision_function(model.named_steps["tfidf"].transform([text]))
            if scores.ndim == 2:
                top = np.argsort(scores[0])[-3:][::-1]
                classes = clf.classes_
                shifted = scores[0] - np.max(scores[0])
                relative = np.exp(shifted) / np.exp(shifted).sum()
                print("Top model scores (relative, not calibrated probabilities):")
                for i in top:
                    print(f"  {classes[i]}: {relative[i]*100:.1f}%")
        print("Note: Prediction is based on the text supplied and may not match every movie's official genre.")
    print("Goodbye!")

if __name__ == "__main__":
    main()
