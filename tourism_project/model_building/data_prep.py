# data_prep.py
# ---------------------------------------------------------
# Loads the raw dataset from the Hugging Face Dataset space,
# cleans it, encodes it, splits it into train/test sets,
# saves them locally, and pushes the processed splits back
# to the same Hugging Face Dataset space.
# ---------------------------------------------------------

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi, hf_hub_download

HF_USERNAME = os.getenv("HF_USERNAME", "arya-singh-17")
DATASET_REPO_ID = f"{HF_USERNAME}/tourism-wellness-package-dataset"
HF_TOKEN = os.getenv("HF_TOKEN")

api = HfApi(token=HF_TOKEN)

DROP_COLS = ["Unnamed: 0", "CustomerID"]
GENDER_MAP = {"Fe Male": "Female"}
MARITAL_MAP = {"Unmarried": "Single"}


def load_raw_data() -> pd.DataFrame:
    local_path = hf_hub_download(
        repo_id=DATASET_REPO_ID, filename="tourism.csv",
        repo_type="dataset", token=HF_TOKEN,
    )
    return pd.read_csv(local_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in DROP_COLS:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    df["Gender"] = df["Gender"].replace(GENDER_MAP)
    df["MaritalStatus"] = df["MaritalStatus"].replace(MARITAL_MAP)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "ProdTaken" in numeric_cols:
        numeric_cols.remove("ProdTaken")
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    cat_cols = df.select_dtypes(include="object").columns.tolist() + \
               [c for c in df.columns if str(df[c].dtype) == "str"]
    cat_cols = list(set(cat_cols))
    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    df.drop_duplicates(inplace=True)
    return df.reset_index(drop=True)


def split_and_save(df: pd.DataFrame, out_dir="tourism_project/data"):
    os.makedirs(out_dir, exist_ok=True)
    X = df.drop(columns=["ProdTaken"])
    y = df["ProdTaken"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    train_path = os.path.join(out_dir, "train.csv")
    test_path = os.path.join(out_dir, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_path, test_path


def upload_processed_splits(train_path, test_path):
    api.upload_file(path_or_fileobj=train_path, path_in_repo="train.csv",
                     repo_id=DATASET_REPO_ID, repo_type="dataset")
    api.upload_file(path_or_fileobj=test_path, path_in_repo="test.csv",
                     repo_id=DATASET_REPO_ID, repo_type="dataset")
    print(f"Train/Test splits uploaded to: https://huggingface.co/datasets/{DATASET_REPO_ID}")


if __name__ == "__main__":
    raw_df = load_raw_data()
    print("Raw shape:", raw_df.shape)
    cleaned_df = clean_data(raw_df)
    print("Cleaned shape:", cleaned_df.shape)
    train_path, test_path = split_and_save(cleaned_df)
    print(f"Saved: {train_path}, {test_path}")
    upload_processed_splits(train_path, test_path)
