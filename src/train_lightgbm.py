
import joblib
import pandas as pd

from lightgbm import LGBMRegressor

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.config import (
    load_dataset,
    TARGET,
    OUTPUT_DIR,
    MODEL_DIR,
    ensure_output_dirs
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

ensure_output_dirs()

df = load_dataset()

# Explicitly remove target, earlier grades and alcohol features
DROP_COLUMNS = ["G1", "G2", "G3", "Dalc", "Walc"]

X = df.drop(columns=DROP_COLUMNS)
y = df[TARGET]

print("=" * 60)
print("STUDENT PERFORMANCE - LIGHTGBM TRAINING")
print("=" * 60)

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Target:", TARGET)

assert X.shape[1] == 28, (
    f"Expected 28 features, found {X.shape[1]}"
)


# ==========================================
# 2. IDENTIFY FEATURE TYPES
# ==========================================

numeric_features = [
    col for col in X.columns
    if pd.api.types.is_numeric_dtype(X[col])
]

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

print("\nNumeric Features:", len(numeric_features))
print("Categorical Features:", len(categorical_features))


# ==========================================
# 3. PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ==========================================
# 4. LIGHTGBM PIPELINE
# ==========================================

lgbm_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LGBMRegressor(
        objective="regression",
        random_state=42,
        n_jobs=1,
        verbosity=-1
    ))
])


# ==========================================
# 5. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ==========================================
# 6. HYPERPARAMETER TUNING
# ==========================================

param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_depth": [-1, 5, 10],
    "model__num_leaves": [15, 31],
    "model__min_child_samples": [10, 20]
}

grid_search = GridSearchCV(
    estimator=lgbm_pipeline,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=5,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

print("\nStarting LightGBM Hyperparameter Tuning...")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print(
    "\nBest Cross-Validation MAE:",
    round(-grid_search.best_score_, 4)
)


# ==========================================
# 7. TEST SET EVALUATION
# ==========================================

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========== LIGHTGBM TEST RESULTS ==========")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))


# ==========================================
# 8. SAVE TRAINED MODEL
# ==========================================

model_path = MODEL_DIR / "optimized_lightgbm.joblib"

joblib.dump(best_model, model_path)

print("\nModel saved:")
print(model_path)


# ==========================================
# 9. SAVE TUNING RESULTS
# ==========================================

results_df = pd.DataFrame(grid_search.cv_results_)

results_path = OUTPUT_DIR / "lightgbm_tuning_results.csv"

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 10. SAVE MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame([{
    "Model": "LightGBM",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "CV_MAE": -grid_search.best_score_
}])

comparison_path = OUTPUT_DIR / "lightgbm_comparison.csv"

comparison.to_csv(
    comparison_path,
    index=False
)


# ==========================================
# 11. VERIFY FEATURES
# ==========================================

print("\n========== FEATURE VERIFICATION ==========")

expected_features = list(best_model.feature_names_in_)

print("Expected Features:", len(expected_features))
print("Feature Names:")

for feature in expected_features:
    print("-", feature)

assert len(expected_features) == 28
assert "Dalc" not in expected_features
assert "Walc" not in expected_features
assert "G1" not in expected_features
assert "G2" not in expected_features
assert "G3" not in expected_features

print("\nFeature verification successful!")


# ==========================================
# 12. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("LIGHTGBM TRAINING COMPLETED!")
print("=" * 60)
