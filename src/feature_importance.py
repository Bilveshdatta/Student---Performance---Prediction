
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    load_dataset,
    DROP_FROM_FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
    FIGURE_DIR,
    ensure_output_dirs
)


# ==========================================
# 1. LOAD DATASET AND MODEL
# ==========================================

ensure_output_dirs()

df = load_dataset()

X = df.drop(columns=DROP_FROM_FEATURES)
y = df["G3"]

model_path = MODEL_DIR / "best_model.joblib"

model = joblib.load(model_path)

print("=" * 60)
print("STUDENT PERFORMANCE - FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)

print("\nDataset Shape:", df.shape)
print("Number of Input Features:", X.shape[1])
print("Target Variable: G3")

print("\nRandom Forest model loaded successfully.")


# ==========================================
# 2. EXTRACT PREPROCESSING AND MODEL
# ==========================================

preprocessor = model.named_steps["preprocessor"]
random_forest = model.named_steps["model"]

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Extract feature importance
importance_values = random_forest.feature_importances_


# ==========================================
# 3. CREATE FEATURE IMPORTANCE DATAFRAME
# ==========================================

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort from highest to lowest
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

importance_df.insert(
    0,
    "Rank",
    range(1, len(importance_df) + 1)
)


# ==========================================
# 4. CLEAN FEATURE NAMES
# ==========================================

importance_df["Feature"] = (
    importance_df["Feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

print("\n========== TOP 20 IMPORTANT FEATURES ==========")

print(
    importance_df.head(20).to_string(
        index=False,
        formatters={
            "Importance": "{:.5f}".format
        }
    )
)


# ==========================================
# 5. SAVE COMPLETE FEATURE IMPORTANCE
# ==========================================

csv_path = OUTPUT_DIR / "feature_importance.csv"

importance_df.to_csv(
    csv_path,
    index=False
)

print("\nFeature importance CSV saved:")
print(csv_path)


# ==========================================
# 6. VISUALIZE TOP 15 FEATURES
# ==========================================

top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Student Attributes")

plt.title(
    "Top 15 Features Influencing Mathematics Grade Prediction"
)

plt.tight_layout()

figure_path = FIGURE_DIR / "feature_importance.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFeature importance chart saved:")
print(figure_path)


# ==========================================
# 7. TOP 5 FEATURES
# ==========================================

print("\n========== TOP 5 FEATURES ==========")

for _, row in importance_df.head(5).iterrows():

    print(
        f"{row['Rank']}. {row['Feature']} "
        f"- {row['Importance']:.5f}"
    )


# ==========================================
# 8. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("=" * 60)
