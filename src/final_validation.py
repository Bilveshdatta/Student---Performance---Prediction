
import joblib
import pandas as pd

from sklearn.model_selection import RepeatedKFold, cross_validate

from src.config import (
    load_dataset,
    TARGET,
    OUTPUT_DIR,
    MODEL_DIR,
    ensure_output_dirs
)


# ==========================================
# 1. LOAD DATASET AND CURRENT MODEL
# ==========================================

ensure_output_dirs()

df = load_dataset()

# Load the latest trained Random Forest model
rf_path = MODEL_DIR / "best_model.joblib"

if not rf_path.exists():
    raise FileNotFoundError(f"Model not found: {rf_path}")

rf_model = joblib.load(rf_path)

# Get the exact 28 features expected by the current model
expected_features = list(rf_model.feature_names_in_)

# Verify that all expected features exist in the dataset
missing_features = [
    col for col in expected_features if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing features in dataset: {missing_features}"
    )

# Use exactly the same features as the current application
X = df[expected_features]
y = df[TARGET]

print("=" * 60)
print("STUDENT PERFORMANCE - FINAL MODEL VALIDATION")
print("=" * 60)

print("Dataset Shape:", df.shape)
print("Number of Input Features:", X.shape[1])
print("Target Variable:", TARGET)


# ==========================================
# 2. LOAD COMPATIBLE MODELS
# ==========================================

model_files = {
    "Random Forest": "best_model.joblib",
    "XGBoost": "optimized_xgboost.joblib",
    "LightGBM": "optimized_lightgbm.joblib"
}

loaded_models = {}

print("\nChecking Model Compatibility...")

for model_name, filename in model_files.items():

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        print(f"{model_name}: File not found. Skipping.")
        continue

    model = joblib.load(model_path)

    model_features = getattr(model, "feature_names_in_", None)

    if model_features is None:
        print(
            f"{model_name}: Cannot verify input features. Skipping."
        )
        continue

    if list(model_features) != expected_features:
        print(
            f"{model_name}: Feature mismatch "
            f"({len(model_features)} features). Skipping."
        )
        continue

    loaded_models[model_name] = model
    print(f"{model_name}: Compatible ({len(model_features)} features)")


if not loaded_models:
    raise ValueError("No compatible models available for validation.")


# ==========================================
# 3. REPEATED CROSS-VALIDATION
# ==========================================

cv = RepeatedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}

results = []

print("\n" + "=" * 60)
print("STARTING REPEATED 5-FOLD CROSS-VALIDATION")
print("=" * 60)

for model_name, model in loaded_models.items():

    print(f"\nEvaluating: {model_name}")

    scores = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    mae_scores = -scores["test_MAE"]
    rmse_scores = -scores["test_RMSE"]
    r2_scores = scores["test_R2"]

    results.append({
        "Model": model_name,
        "Mean_MAE": mae_scores.mean(),
        "Std_MAE": mae_scores.std(),
        "Mean_RMSE": rmse_scores.mean(),
        "Std_RMSE": rmse_scores.std(),
        "Mean_R2": r2_scores.mean(),
        "Std_R2": r2_scores.std()
    })

    print("Mean MAE:", round(mae_scores.mean(), 4))
    print("Mean RMSE:", round(rmse_scores.mean(), 4))
    print("Mean R2:", round(r2_scores.mean(), 4))


# ==========================================
# 4. CREATE FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean_MAE",
    ascending=True
).reset_index(drop=True)

results_df.insert(
    0,
    "Rank",
    range(1, len(results_df) + 1)
)

print("\n" + "=" * 75)
print("FINAL MODEL VALIDATION RESULTS")
print("=" * 75)

print(results_df.round(4).to_string(index=False))


# ==========================================
# 5. IDENTIFY TOP MODEL
# ==========================================

best_result = results_df.iloc[0]

print("\n" + "=" * 60)
print("TOP MODEL BY MEAN MAE")
print("=" * 60)

print("Model:", best_result["Model"])
print("Mean MAE:", round(best_result["Mean_MAE"], 4))
print("Mean RMSE:", round(best_result["Mean_RMSE"], 4))
print("Mean R2:", round(best_result["Mean_R2"], 4))


# ==========================================
# 6. SAVE RESULTS
# ==========================================

output_path = OUTPUT_DIR / "final_validation_results.csv"

results_df.to_csv(output_path, index=False)

print("\nResults saved successfully:")
print(output_path)


# ==========================================
# 7. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("FINAL VALIDATION COMPLETED!")
print("=" * 60)
