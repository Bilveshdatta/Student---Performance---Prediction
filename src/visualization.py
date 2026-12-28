import matplotlib.pyplot as plt
import seaborn as sns
from .config import load_dataset, ensure_output_dirs, FIGURE_DIR

def main():
    df = load_dataset()
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")

    # 1. Final grade distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="G3", bins=10, kde=True)
    plt.title("Distribution of Final Mathematics Grades")
    plt.xlabel("Final Grade (G3)")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "grade_distribution.png", dpi=300)
    plt.show()
    plt.close()

    # 2. Final grade boxplot
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df["G3"])
    plt.title("Boxplot of Final Mathematics Grades")
    plt.xlabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "grade_boxplot.png", dpi=300)
    plt.show()
    plt.close()

    # 3. Numerical correlation heatmap
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Numerical Features")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=300)
    plt.show()
    plt.close()

    print(f"Saved figures in: {FIGURE_DIR}")

if __name__ == "__main__":
    main()
