# Movie Genre Classification

A text-classification machine-learning project that predicts a movie genre from its title and plot synopsis.

## Models
Three classifiers are trained and compared:
1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (Linear SVM)

The best model is selected using **macro F1-score**, so each genre contributes equally to the selection metric.

## Dataset
The project uses the IMDb genre-classification text files with 27 genre labels. Each training row has the format:

```text
ID ::: TITLE ::: GENRE ::: DESCRIPTION
```

The original dataset files are large, so they are **not committed to this repository**. Obtain the dataset from its original source and place these files in the `data/` folder:
- `train_data.txt`
- `test_data.txt`
- `test_data_solution.txt`

See `data/README.md` for details. Do not rename the files unless you also change the paths in `train_model.py`.

## Setup (Windows / VS Code)

Python 3.11 or 3.12 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train and evaluate

```powershell
python train_model.py
```

Training creates:
- `models/best_movie_genre_model.joblib`
- `models/all_movie_genre_models.joblib`
- `results/model_comparison.csv`
- `results/metrics.json`
- `results/classification_report.txt`
- `results/top_text_features.csv` (for linear models)
- `plots/genre_distribution.png`
- `plots/model_comparison.png`
- `plots/confusion_matrix.png`

## Predict from terminal

```powershell
python predict_movie.py
```

Enter a movie title and plot description when prompted.

## Optional Streamlit dashboard

```powershell
python -m streamlit run app.py
```

The dashboard offers genre prediction, model evaluation, model comparison, confusion-matrix and genre-distribution views.

## Validation result from the development run

A stratified 80/20 split of the 54,214 training examples produced the following initial validation results:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 58.43% | 41.99% |
| Linear SVM | 58.55% | 39.34% |
| Multinomial Naive Bayes | 49.18% | 8.93% |

**Selected model: Logistic Regression**, using macro F1 as the selection criterion. Results can vary if the dataset, preprocessing, package versions, or split settings change.

## Important interpretation note
The model predicts from the text supplied; it is not an official movie database lookup. The dashboard and terminal app label Linear SVM score outputs as relative scores rather than calibrated probabilities. A predicted genre is an estimate and may differ from a movie's official multi-genre tags.

## Project structure

```text
Movie-Genre-Classification-ML/
├── app.py
├── train_model.py
├── predict_movie.py
├── requirements.txt
├── data/
│   └── README.md
├── models/       # generated after training; not committed
├── plots/        # generated after training
└── results/      # generated after training
```
