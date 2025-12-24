import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os


def load_data(input_path: str) -> pd.DataFrame:
    """
    Load raw dataset
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File tidak ditemukan: {input_path}")
    
    df = pd.read_csv(input_path)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values:
    - Numerical: median
    - Categorical: mode
    """

    # Replace string 'nan' to np.nan
    df["BPMeds"] = df["BPMeds"].replace("nan", np.nan)

    numerical_cols = ['cigsPerDay', 'totChol', 'BMI', 'heartRate', 'glucose']
    for col in numerical_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    categorical_cols = ['education', 'BPMeds']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].replace("nan", np.nan)
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows
    """
    df = df.drop_duplicates()
    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle outliers using capping (5% - 95%)
    """
    numerical_cols = [
        'age', 'cigsPerDay', 'totChol', 'sysBP',
        'diaBP', 'BMI', 'heartRate', 'glucose'
    ]

    for col in numerical_cols:
        if col in df.columns:
            lower = df[col].quantile(0.05)
            upper = df[col].quantile(0.95)
            df[col] = np.where(df[col] < lower, lower, df[col])
            df[col] = np.where(df[col] > upper, upper, df[col])

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encoding:
    - Label Encoding for target
    - One Hot Encoding for categorical features
    """

    # Target Encoding
    df['Heart_ stroke'] = (
        df['Heart_ stroke']
        .astype(str)
        .str.strip()
        .str.title()
        .map({'Yes': 1, 'No': 0})
    )

    categorical_cols = [
        'Gender', 'education', 'prevalentStroke',
        'currentSmoker', 'BPMeds', 'prevalentHyp', 'diabetes'
    ]

    existing_cols = [col for col in categorical_cols if col in df.columns]

    if existing_cols:
        df = pd.get_dummies(
            df,
            columns=existing_cols,
            drop_first=True,
            dtype=int
        )

    return df


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize numerical & binary features
    """

    columns_to_scale = [
        'age', 'cigsPerDay', 'totChol', 'sysBP', 'diaBP',
        'BMI', 'heartRate', 'glucose',
        'Gender_Male', 'education_postgraduate',
        'education_primaryschool', 'education_uneducated',
        'prevalentStroke_yes', 'currentSmoker_Yes',
        'BPMeds_Yes', 'prevalentHyp_Yes', 'diabetes_Yes'
    ]

    scaler = StandardScaler()

    cols_exist = [
        col for col in columns_to_scale
        if col in df.columns and col != 'Heart_ stroke'
    ]

    df[cols_exist] = scaler.fit_transform(df[cols_exist])

    return df


def save_data(df: pd.DataFrame, output_path: str) -> None:
    """
    Save preprocessed dataset
    """
    df.to_csv(output_path, index=False)


def run_preprocessing(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Full preprocessing pipeline
    """

    df = load_data(input_path)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = handle_outliers(df)
    df = encode_features(df)
    df = scale_features(df)
    save_data(df, output_path)

    return df


if __name__ == "__main__":
    path_input = "../namadataset_raw/heartdisease.csv"
    path_output = "heartdisease_preprocessing.csv"

    run_preprocessing(path_input, path_output)
    print("✅ Preprocessing selesai. Dataset siap untuk training.")
