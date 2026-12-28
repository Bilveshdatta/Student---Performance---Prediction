
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    load_dataset,
    MODEL_DIR,
    OUTPUT_DIR,
    TARGET,
    ensure_output_dirs
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42

DROP_COLUMNS = [
    "G1",
    "G2",
    "G3",
    "Dalc",
    "Walc"
]


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def main():

    print("\n========== STUDENT PERFORMANCE MODEL TRAINING ==========")

    ensure_output_dirs()

    df = load_dataset()

    print("\nDataset shape:", df.shape)

    # Check required target
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found.")

    # Remove target and unwanted features
    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]

    print("\nFeatures used:", X.shape[1])
    print("Target:", TARGET)

    print("\nExcluded columns:")
    print(DROP_COLUMNS)

    print("\nTraining features:")
    print(X.columns.tolist())

    # Save the feature list
    pd.DataFrame({
        "Feature": X.columns
    }).to_csv(
        OUTPUT_DIR / "training_features.csv",
        index=False
    )


    # --------------------------------------------------
    # 3. IDENTIFY FEATURE TYPES
    # --------------------------------------------------

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    print("\nNumerical features:", numerical_features)
    print("\nCategorical features:", categorical_features)


    # --------------------------------------------------
    # 4. PREPROCESSING
    # --------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ]
    )


    # --------------------------------------------------
    # 5. TRAIN-TEST SPLIT
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    print("\nTraining samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])


    # --------------------------------------------------
    # 6. RANDOM FOREST PIPELINE
    # --------------------------------------------------

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )


    # --------------------------------------------------
    # 7. HYPERPARAMETER TUNING
    # --------------------------------------------------

    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": [0.7, 1.0]
    }

    print("\nStarting Random Forest hyperparameter tuning...")
    print("Total configurations:", 162)
    print("Cross-validation folds: 5")

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=5,
        n_jobs=-1,
        verbose=2
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\n========== BEST MODEL ==========")
    print("Best parameters:")
    print(grid_search.best_params_)

    print("\nBest cross-validation MAE:")
    print(round(-grid_search.best_score_, 4))


    # --------------------------------------------------
    # 8. TEST SET EVALUATION
    # --------------------------------------------------

    predictions = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\n========== TEST RESULTS ==========")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")


    # --------------------------------------------------
    # 9. SAVE TRAINED MODEL
    # --------------------------------------------------

    model_path = MODEL_DIR / "best_model.joblib"

    joblib.dump(best_model, model_path)

    print("\nModel saved successfully:")
    print(model_path)


    # --------------------------------------------------
    # 10. SAVE RESULTS
    # --------------------------------------------------

    results = pd.DataFrame([
        {
            "Model": "Optimized Random Forest",
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "CV_MAE": -grid_search.best_score_
        }
    ])

    results.to_csv(
        OUTPUT_DIR / "updated_model_results.csv",
        index=False
    )

    print("\nResults saved to:")
    print(OUTPUT_DIR / "updated_model_results.csv")

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
