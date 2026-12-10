
import pandas as pd
from pathlib import Path

# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Define the dataset path
DATA_PATH = PROJECT_DIR / "data" / "raw" / "hotel_bookings.csv"


def load_dataset():
    """Load the hotel booking dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\n========== DATA INGESTION SUCCESSFUL ==========")

    # Dataset dimensions
    print("\n1. Dataset dimensions:")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # First five records
    print("\n2. First five records:")
    print(df.head())

    # Column names
    print("\n3. Column names:")
    print(df.columns.tolist())

    # Data types
    print("\n4. Data types:")
    print(df.dtypes)

    # Missing values
    print("\n5. Missing values:")
    print(df.isnull().sum().sort_values(ascending=False))

    # Summary statistics
    print("\n6. Summary statistics:")
    print(df.describe(include="all").T)

    print("\n===============================================")

    return df


if __name__ == "__main__":
    dataset = load_dataset()
