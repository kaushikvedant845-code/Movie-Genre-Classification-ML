# Movie Genre Classification using Machine Learning

## Project Overview

This project predicts the genre of a movie using its title and plot description. It uses Natural Language Processing (NLP) and Machine Learning techniques to classify movie genres.

The project also includes a simple Streamlit web interface where users can enter a movie title or plot description and get genre predictions.

## Technologies Used

- Python 3.12
- Machine Learning
- Natural Language Processing (NLP)
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Streamlit


## How to Run the Project

`Terminal → New Terminal`

###  Create a Virtual Environment

For Windows PowerShell:


py -3.12 -m venv .venv
```

###  Activate the Environment


.\.venv\Scripts\Activate.ps1
```

###  Install Required Libraries


python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application


python -m streamlit run app.py
```

## How to Use the Application

1. Open the Movie Genre Classification web application.
2. Enter a movie title or plot description in the input field.
3. Click the prediction button.
4. The application will display the predicted movie genre.

## Model Information

The project uses a trained Machine Learning model to predict movie genres based on textual information.

The trained model files are stored in the `models` folder and are loaded by the application during execution.

**Note:** The trained model files must be included in the ZIP file. Retraining is not required to run the application if the saved model files are present.

## Optional: Train the Model Again

If you want to train the model again, make sure the required training dataset is available inside the `data` folder.

Run:

```powershell
python train_model.py
```

## Important Notes

- Use Python 3.12 for the recommended environment.
- Keep the `models` folder in the project directory.
- Do not rename or move the required project files.
- The virtual environment does not need to be included in the submitted ZIP file.

## Internship Project

**Project:** Movie Genre Classification

**Internship:** Machine Learning Internship

**Organization:** CodSoft

**Submitted by:** Vedant

**Course:** B.Tech – Computer Science and Engineering
