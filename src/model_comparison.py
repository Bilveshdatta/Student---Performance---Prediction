
import pandas as pd
import matplotlib.pyplot as plt

from src.config import OUTPUT_DIR, FIGURE_DIR, ensure_output_dirs


# ==========================================
# 1. LOAD VALIDATION RESULTS
# ==========================================

ensure_output_dirs()

RESULTS_PATH = OUTPUT_DIR / "final_validation_results.csv"

if not RESULTS_PATH.exists():
    raise FileNotFoundError(
        f"Validation results not found: {RESULTS_PATH}"
    )

df = pd.read_csv(RESULTS_PATH)

print("=" * 60)
print("STUDENT PERFORMANCE - MODEL COMPARISON")
print("=" * 60)

print("\nValidation Results:")
print(df.round(4).to_string(index=False))


# ==========================================
# 2. DEFINE CHART FUNCTION
# ==========================================

def create_comparison_chart(
    data,
    metric,
    title,
    ylabel,
    filename,
    lower_is_better=True
):

    data = data.sort_values(
        by=metric,
        ascending=lower_is_better
    )

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        data["Model"],
        data[metric],
        width=0.55
    )

    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("Machine Learning Models")
    plt.ylabel(ylabel)

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    plt.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
        fontsize=10
    )

    plt.tight_layout()

    output_path = FIGURE_DIR / filename

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nChart saved: {output_path}")

    plt.show()
    plt.close()


# ==========================================
# 3. MAE COMPARISON
# ==========================================

create_comparison_chart(
    data=df,
    metric="Mean_MAE",
    title="Model Comparison - Mean Absolute Error",
    ylabel="Mean MAE (Lower is Better)",
    filename="model_comparison_mae.png",
    lower_is_better=True
)


# ==========================================
# 4. RMSE COMPARISON
# ==========================================

create_comparison_chart(
    data=df,
    metric="Mean_RMSE",
    title="Model Comparison - Root Mean Squared Error",
    ylabel="Mean RMSE (Lower is Better)",
    filename="model_comparison_rmse.png",
    lower_is_better=True
)


# ==========================================
# 5. R2 COMPARISON
# ==========================================

create_comparison_chart(
    data=df,
    metric="Mean_R2",
    title="Model Comparison - R2 Score",
    ylabel="Mean R2 (Higher is Better)",
    filename="model_comparison_r2.png",
    lower_is_better=False
)


# ==========================================
# 6. IDENTIFY BEST MODEL
# ==========================================

best_model = df.loc[df["Mean_MAE"].idxmin()]

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Model:", best_model["Model"])
print("Mean MAE:", round(best_model["Mean_MAE"], 4))
print("Mean RMSE:", round(best_model["Mean_RMSE"], 4))
print("Mean R2:", round(best_model["Mean_R2"], 4))


# ==========================================
# 7. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("MODEL COMPARISON COMPLETED!")
print("=" * 60)
