# Student Performance Prediction

A machine-learning regression project that predicts a student's final Mathematics grade (`G3`) using academic, family, social, and lifestyle-related attributes from the UCI Student Performance dataset.

The project compares Random Forest, XGBoost, and LightGBM models and provides an interactive prediction interface using Streamlit.


## Project Overview


- **Problem type:** Regression
- **Dataset:** UCI Student Performance – Mathematics
- **Dataset size:** 395 records, 33 columns
- **Target variable:** `G3` (final Mathematics grade, 0–20)
- **Input features:** 28
- **Best-performing model:** Random Forest

`G1` and `G2` are excluded to prevent earlier examination grades from being used as predictors. Alcohol consumption fields (`Dalc` and `Walc`) are also excluded from model inputs.
## 🚀 Live Application

Try the deployed Student Performance Prediction application:

**[Open Student Performance Prediction App](https://student---performance---prediction-cdgbgumgtgd4swes9rs7x6.streamlit.app/)**

The application allows users to enter student information and receive a predicted Mathematics final grade (G3).

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Matplotlib
- Joblib
- Streamlit

## Machine Learning Workflow

1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Exploratory data analysis (EDA)
4. Feature selection
5. Model training and optimization
6. Model evaluation
7. Repeated 5-fold cross-validation (3 repeats)
8. Feature importance analysis
9. Interactive prediction using Streamlit

## Models Compared

Three machine-learning regression models were evaluated:

- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor

### Final Model Validation Results

The following results were obtained using repeated 5-fold cross-validation with 3 repeats.

| Model | Mean MAE | Mean RMSE | Mean R² |
|---|---:|---:|---:|
| Random Forest | **2.9422** | **3.8802** | **0.2641** |
| XGBoost | 3.0177 | 3.9349 | 0.2452 |
| LightGBM | 3.1074 | 4.0282 | 0.2110 |

**Random Forest was selected as the best-performing model** based on its lowest mean MAE.

### Understanding the Metrics

- **MAE:** Average absolute difference between actual and predicted grades. Lower is better.
- **RMSE:** Penalizes larger prediction errors. Lower is better.
- **R²:** Measures the proportion of grade variation explained by the model. Higher is better.

The Random Forest model achieved a mean MAE of approximately 2.94 grade points and a mean R² of 0.2641. These results indicate moderate predictive performance, with considerable variation in individual predictions.

## Model Comparison Visualizations

Three charts are generated to compare the models:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Generated charts are stored in `outputs/figures/`.

## Feature Importance Analysis

Feature importance analysis was performed using the Random Forest model to identify which input features contributed most to its predictions.

The analysis helps understand model behavior, but feature importance does not establish causation.

## Streamlit Web Application

The project includes an interactive Streamlit application.

Users can enter student-related information and receive an estimated final Mathematics grade.

The interface includes:
- Academic information
- Study habits and daily activities
- Sports and other extracurricular activities
- Family and social background
- Health and well-being

The detailed sports and activity fields are collected for display. The model uses the dataset's original combined extracurricular-activities field rather than the detailed sports categories or hours.

**Note:** This application is intended for educational and demonstration purposes, not for making consequential decisions about students.

## Project Structure

```text
Student_Performance_Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── student-mat.csv
│   └── README.md
│
├── models/
│   ├── best_model.joblib
│   ├── optimized_xgboost.joblib
│   └── optimized_lightgbm.joblib
│
├── outputs/
│   ├── final_validation_results.csv
│   ├── feature_importance.csv
│   └── figures/
│       ├── model_comparison_mae.png
│       ├── model_comparison_rmse.png
│       ├── model_comparison_r2.png
│       └── feature_importance.png
│
└── src/
    ├── __init__.py
    ├── config.py
    ├── eda.py
    ├── visualization.py
    ├── categorical_analysis.py
    ├── train_model.py
    ├── train_xgboost.py
    ├── train_lightgbm.py
    ├── final_validation.py
    ├── feature_importance.py
    └── model_comparison.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Student_Performance_Prediction.git
cd Student_Performance_Prediction
```

### 2. Create a virtual environment

For Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Download the UCI Student Performance dataset and place `student-mat.csv` inside the `data/` folder.

### 5. Run the application

After the trained model files are available, launch:

```powershell
python -m streamlit run app.py
```

### 6. Run model validation and comparison

```powershell
python -m src.final_validation
python -m src.model_comparison
```

The validation results are saved to `outputs/final_validation_results.csv`, and the comparison charts are saved to `outputs/figures/`.

## Dataset Source

Cortez, P. (2008). *Student Performance*. UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/320/student

## Limitations

- The dataset contains only 395 Mathematics records.
- Model performance may vary with different data splits.
- The predictive performance is moderate, not highly accurate.
- Relationships learned by the model do not imply causation.
- Predictions are estimates and should not be used as definitive judgments about students.

## Future Improvements

- Evaluate additional regression algorithms.
- Explore more robust hyperparameter optimization.
- Improve generalization using additional student datasets.
- Enhance the Streamlit interface and prediction explanations.


### Application Screenshots

**Home Page**

![Home Page](screenshots/home.png)

**Student Input Form**

![Student Input Form](screenshots/input_form.png)

**Prediction Result**

![Prediction Result](screenshots/prediction_result.png)
