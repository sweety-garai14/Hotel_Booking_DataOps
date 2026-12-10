
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "hotel_bookings_processed.csv"
)

REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_cramers_v(x, y):
    """Calculate Cramer's V association between two categorical variables."""

    confusion_matrix = pd.crosstab(x, y)

    chi2 = chi2_contingency(confusion_matrix)[0]

    n = confusion_matrix.sum().sum()

    rows, cols = confusion_matrix.shape

    if n == 0 or min(rows - 1, cols - 1) == 0:
        return np.nan

    return np.sqrt(
        chi2 / (n * min(rows - 1, cols - 1))
    )


def correlation_analysis(df):

    print("\n========== NUMERICAL CORRELATION ANALYSIS ==========")

    # Select numerical columns
    numeric_df = df.select_dtypes(include=np.number)

    # Pearson correlation matrix
    correlation_matrix = numeric_df.corr(method="pearson")

    print("\nPearson Correlation Matrix:")
    print(correlation_matrix.round(3))

    # Visualize numerical correlations
    plt.figure(figsize=(16, 12))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7}
    )

    plt.title("Pearson Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "numerical_correlation.png",
        dpi=300
    )

    plt.close()

    print("\nNumerical correlation heatmap saved.")


def categorical_association_analysis(df):

    print("\n========== CATEGORICAL ASSOCIATION ANALYSIS ==========")

    categorical_columns = [
        "hotel",
        "arrival_date_month",
        "meal",
        "country",
        "market_segment",
        "distribution_channel",
        "reserved_room_type",
        "assigned_room_type",
        "deposit_type",
        "customer_type"
    ]

    # Include cancellation status in the categorical analysis
    categorical_df = df[categorical_columns].copy()

    categorical_df["is_canceled"] = (
        df["is_canceled"].astype(str)
    )

    # Calculate Cramer's V for every pair
    columns = categorical_df.columns

    association_matrix = pd.DataFrame(
        index=columns,
        columns=columns,
        dtype=float
    )

    for col1 in columns:
        for col2 in columns:

            association_matrix.loc[col1, col2] = calculate_cramers_v(
                categorical_df[col1],
                categorical_df[col2]
            )

    print("\nCramer's V Association Matrix:")
    print(association_matrix.round(3))

    # Visualize categorical associations
    plt.figure(figsize=(14, 11))

    sns.heatmap(
        association_matrix,
        annot=True,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        fmt=".2f"
    )

    plt.title("Cramer's V Categorical Association Heatmap")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "categorical_association.png",
        dpi=300
    )

    plt.close()

    print("\nCategorical association heatmap saved.")


def perform_binning():

    print("\n========== BINNING ANALYSIS ==========")

    # Use the original dataset so lead_time remains in days
    raw_df = pd.read_csv(
        PROJECT_DIR / "data" / "raw" / "hotel_bookings.csv"
    )

    # Group lead time into meaningful intervals
    bins = [-1, 7, 30, 90, 180, float("inf")]

    labels = [
        "0-7 days",
        "8-30 days",
        "31-90 days",
        "91-180 days",
        "Above 180 days"
    ]

    raw_df["lead_time_group"] = pd.cut(
        raw_df["lead_time"],
        bins=bins,
        labels=labels
    )

    # Calculate cancellation statistics for each group
    bin_analysis = raw_df.groupby(
        "lead_time_group",
        observed=False
    ).agg(
        total_bookings=("is_canceled", "count"),
        cancellation_rate=("is_canceled", "mean")
    ).reset_index()

    bin_analysis["cancellation_rate"] *= 100

    print("\nLead Time Binning Results:")
    print(bin_analysis)

    # Save results
    bin_analysis.to_csv(
        REPORT_DIR / "lead_time_binning.csv",
        index=False
    )

    # Visualize cancellation rates
    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=bin_analysis,
        x="lead_time_group",
        y="cancellation_rate"
    )

    plt.title("Cancellation Rate by Booking Lead Time")
    plt.xlabel("Lead Time Group")
    plt.ylabel("Cancellation Rate (%)")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "lead_time_binning.png",
        dpi=300
    )

    plt.close()

    print("\nBinning analysis completed.")



def perform_encoding(df):

    print("\n========== CATEGORICAL ENCODING ==========")

    # Exclude target and outcome-related columns
    excluded_columns = [
        "is_canceled",
        "reservation_status",
        "reservation_status_date"
    ]

    feature_df = df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    # Identify categorical columns
    categorical_columns = feature_df.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    print("\nCategorical columns selected:")
    print(categorical_columns)

    # Apply one-hot encoding
    encoded_df = pd.get_dummies(
        feature_df,
        columns=categorical_columns,
        dtype=int
    )

    print("\nOriginal feature shape:", feature_df.shape)
    print("Encoded feature shape:", encoded_df.shape)

    print("\nEncoding sample:")
    print(encoded_df.head())

    print("\nCategorical encoding completed.")

    return encoded_df


def calculate_feature_importance(df):

    print("\n========== FEATURE IMPORTANCE ==========")

    # Target variable
    X = df.drop(
        columns=[
            "is_canceled",
            "reservation_status",
            "reservation_status_date"
        ]
    )

    y = df["is_canceled"].astype(int)

    # Encode categorical features
    X = pd.get_dummies(
        X,
        drop_first=True,
        dtype=int
    )

    print("\nFeature matrix shape:", X.shape)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Random Forest model...")

    model.fit(X_train, y_train)

    # Calculate feature importance
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    print("\nTop 15 Important Features:")
    print(importance_df.head(15).to_string(index=False))

    # Save feature importance
    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    # Visualize top 15 features
    top_features = importance_df.head(15)

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=top_features,
        x="importance",
        y="feature"
    )

    plt.title("Top 15 Features Influencing Cancellation Classification")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()

    print("\nFeature importance analysis completed.")


def perform_univariate_analysis(df):

    print("\n========== UNIVARIATE ANALYSIS ==========")

    # 1. Distribution of booking lead time
    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="lead_time",
        bins=40,
        kde=True
    )

    plt.title("Distribution of Booking Lead Time")
    plt.xlabel("Lead Time (Days)")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "univariate_lead_time.png",
        dpi=300
    )

    plt.close()

    # 2. Distribution of cancellation status
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="is_canceled"
    )

    plt.title("Distribution of Booking Cancellation Status")
    plt.xlabel("Cancellation Status (0 = Not Cancelled, 1 = Cancelled)")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "univariate_cancellation.png",
        dpi=300
    )

    plt.close()

    # 3. Distribution of hotel types
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="hotel"
    )

    plt.title("Distribution of Hotel Types")
    plt.xlabel("Hotel Type")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "univariate_hotel_type.png",
        dpi=300
    )

    plt.close()

    print("Univariate visualizations saved.")


def perform_bivariate_analysis(df):

    print("\n========== BIVARIATE ANALYSIS ==========")

    # Calculate cancellation rate by hotel type
    hotel_analysis = df.groupby("hotel")[
        "is_canceled"
    ].mean().mul(100).reset_index()

    # 1. Hotel type vs cancellation rate
    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=hotel_analysis,
        x="hotel",
        y="is_canceled"
    )

    plt.title("Cancellation Rate by Hotel Type")
    plt.xlabel("Hotel Type")
    plt.ylabel("Cancellation Rate (%)")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "bivariate_hotel_cancellation.png",
        dpi=300
    )

    plt.close()

    # Calculate cancellation rate by market segment
    segment_analysis = df.groupby(
        "market_segment"
    )["is_canceled"].mean().mul(100).reset_index()

    # 2. Market segment vs cancellation rate
    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=segment_analysis,
        x="market_segment",
        y="is_canceled"
    )

    plt.title("Cancellation Rate by Market Segment")
    plt.xlabel("Market Segment")
    plt.ylabel("Cancellation Rate (%)")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "bivariate_segment_cancellation.png",
        dpi=300
    )

    plt.close()

    # Calculate cancellation rate by deposit type
    deposit_analysis = df.groupby(
        "deposit_type"
    )["is_canceled"].mean().mul(100).reset_index()

    # 3. Deposit type vs cancellation rate
    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=deposit_analysis,
        x="deposit_type",
        y="is_canceled"
    )

    plt.title("Cancellation Rate by Deposit Type")
    plt.xlabel("Deposit Type")
    plt.ylabel("Cancellation Rate (%)")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "bivariate_deposit_cancellation.png",
        dpi=300
    )

    plt.close()

    # 4. Lead time vs cancellation status
    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="is_canceled",
        y="lead_time"
    )

    plt.title("Lead Time by Cancellation Status")
    plt.xlabel("Cancellation Status (0 = Not Cancelled, 1 = Cancelled)")
    plt.ylabel("Lead Time (Days)")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "bivariate_lead_time_cancellation.png",
        dpi=300
    )

    plt.close()

    print("Bivariate visualizations saved.")


def run_eda():

    print("Loading processed dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print("Shape:", df.shape)

    # Part A: Correlation analysis
    correlation_analysis(df)
    categorical_association_analysis(df)

    # Part B: Binning
    perform_binning()

    # Part B: Encoding
    encoded_df = perform_encoding(df)

    # Part B: Feature importance
    calculate_feature_importance(df)

    print("\n========== EDA PART A AND B COMPLETED ==========")

    # Part C: Univariate analysis
    raw_df = pd.read_csv(
        PROJECT_DIR / "data" / "raw" / "hotel_bookings.csv"
    )

    perform_univariate_analysis(raw_df)

    # Part C: Bivariate analysis
    perform_bivariate_analysis(raw_df)

    print("\n========== EDA COMPLETED ==========")


if __name__ == "__main__":
    run_eda()