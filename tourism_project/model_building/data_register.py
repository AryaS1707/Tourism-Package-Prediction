# data_register.py
# ---------------------------------------------------------
# Registers the raw tourism.csv dataset on the Hugging Face
# Hub under a Dataset repository so that every later stage of
# the pipeline (data prep, training, CI/CD) pulls data from a
# single versioned source of truth instead of a local file.
# ---------------------------------------------------------

import os
from huggingface_hub import HfApi, create_repo

HF_USERNAME = os.getenv("HF_USERNAME", "your-hf-username")
DATASET_REPO_ID = f"{HF_USERNAME}/tourism-wellness-package-dataset"
LOCAL_DATA_PATH = "tourism_project/data/tourism.csv"

api = HfApi(token=os.getenv("HF_TOKEN"))

def register_dataset():
    create_repo(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        token=os.getenv("HF_TOKEN"),
        exist_ok=True,
        private=False,
    )
    api.upload_file(
        path_or_fileobj=LOCAL_DATA_PATH,
        path_in_repo="tourism.csv",
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
    )
    print(f"Dataset registered at: https://huggingface.co/datasets/{DATASET_REPO_ID}")

if __name__ == "__main__":
    register_dataset()
