import matplotlib.pyplot as plt
import seaborn as sns
from .config import load_dataset, ensure_output_dirs, FIGURE_DIR

CATEGORICAL_COLUMNS = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian", "schoolsup",
    "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic"
]

def main():
    df = load_dataset()
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")

    # Plot selected categorical variables against average G3.
    selected = ["sex", "address", "Mjob", "Fjob", "schoolsup",
                "famsup", "higher", "internet", "romantic"]

    for column in selected:
        summary = df.groupby(column, dropna=False)["G3"].mean().sort_values(ascending=False)
        plt.figure(figsize=(8, 4))
        sns.barplot(x=summary.index.astype(str), y=summary.values)
        plt.title(f"Average Final Grade by {column}")
        plt.xlabel(column)
        plt.ylabel("Average Final Grade (G3)")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        safe_name = column.replace("/", "_")
        plt.savefig(FIGURE_DIR / f"g3_by_{safe_name}.png", dpi=300)
        plt.show()
        plt.close()

    print("Categorical analysis complete.")
    print("Note: group averages describe this dataset; they do not prove causation.")

if __name__ == "__main__":
    main()
