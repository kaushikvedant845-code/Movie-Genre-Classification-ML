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
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        print("Could not load the saved model:", exc)
        print("Retrain it in this environment with: python train_model.py")
        return

    print("=" * 62)
    print("MOVIE GENRE CLASSIFICATION - PREDICTION")
    print("=" * 62)
    print("Enter a movie title and plot description. Type q at either prompt to quit.")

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

        text = f"{title} {description}".strip()
        prediction = model.predict([text])[0]
        print("\n" + "-" * 50)
        print("PREDICTED GENRE:", str(prediction).upper())

        classifier = model.named_steps["classifier"]
        if hasattr(classifier, "predict_proba"):
            scores = model.predict_proba([text])[0]
            classes = classifier.classes_
            label = "Probability"
        else:
            raw = model.decision_function([text])
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            shifted = raw[0] - np.max(raw[0])
            scores = np.exp(shifted) / np.exp(shifted).sum()
            classes = classifier.classes_
            label = "Relative score (not a calibrated probability)"

        top = np.argsort(scores)[::-1][:5]
        print("Top matching genres:")
        for index in top:
            print(f"  {classes[index]}: {scores[index] * 100:.1f}% ({label})")
        print("Note: The model predicts one genre from the text supplied; results are estimates.")

    print("Goodbye!")

if __name__ == "__main__":
    main()
