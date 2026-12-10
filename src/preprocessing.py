
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler


PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = PROJECT_DIR / "data" / "raw" / "hotel_bookings.csv"

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_data():

    print("\n========== DATA PREPROCESSING STARTED ==========")

    # 1. Load original dataset
    df = pd.read_csv(RAW_PATH)

    # 2. Display summary statistics
    print("\n1. SUMMARY STATISTICS")
    print(df.describe(include="all").T)

    # 3. Check missing values
    print("\n2. MISSING VALUES BEFORE IMPUTATION")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # 4. Handle columns with excessive missing values
    # company and agent are identifiers, not continuous features.
    # company has over 94% missing values.
    df = df.drop(columns=["company", "agent"])

    # 5. Impute missing numerical values
    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    numeric_imputer = SimpleImputer(strategy="median")

    df[numeric_columns] = numeric_imputer.fit_transform(
        df[numeric_columns]
    )

    # 6. Impute missing categorical values
    categorical_columns = df.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    categorical_imputer = SimpleImputer(
        strategy="most_frequent"
    )

    df[categorical_columns] = categorical_imputer.fit_transform(
        df[categorical_columns]
    )

    # 7. Display missing values after imputation
    print("\n3. MISSING VALUES AFTER IMPUTATION")
    print(df.isnull().sum().sum())

    # 8. Display data types
    print("\n4. DATA TYPES AFTER IMPUTATION")
    print(df.dtypes)

    # 9. Normalize numerical features
    # Do not normalize the binary target or date/status fields.
    excluded_columns = [
        "is_canceled",
        "reservation_status",
        "reservation_status_date"
    ]

    columns_to_normalize = [
        col for col in numeric_columns
        if col not in excluded_columns
    ]

    scaler = MinMaxScaler()

    df[columns_to_normalize] = scaler.fit_transform(
        df[columns_to_normalize]
    )

    print("\n5. NORMALIZATION COMPLETED")

    print("\nNormalized numerical feature sample:")
    print(df[columns_to_normalize].head())

    # 10. Save processed dataset
    output_path = PROCESSED_DIR / "hotel_bookings_processed.csv"

    df.to_csv(output_path, index=False)

    print("\nProcessed dataset saved at:")
    print(output_path)

    print("\n========== PREPROCESSING COMPLETED ==========")

    return df


if __name__ == "__main__":
    processed_df = preprocess_data()
