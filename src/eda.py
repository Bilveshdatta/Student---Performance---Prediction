from .config import load_dataset

def main():
    df = load_dataset()

    print("\n========== DATASET SHAPE ==========")
    print(df.shape)

    print("\n========== COLUMN NAMES ==========")
    print(df.columns.tolist())

    print("\n========== DATASET INFORMATION ==========")
    df.info()

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATE ROWS ==========")
    print(df.duplicated().sum())

    print("\n========== NUMERICAL SUMMARY ==========")
    print(df.describe())

    print("\n========== FINAL GRADE (G3) ==========")
    print(df["G3"].describe())
    print("\nGrade counts:")
    print(df["G3"].value_counts().sort_index())

if __name__ == "__main__":
    main()
