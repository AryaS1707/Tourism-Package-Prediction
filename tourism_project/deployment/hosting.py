# hosting.py
# ---------------------------------------------------------
# Pushes the Docker-based Streamlit deployment (Dockerfile,
# app.py, requirements.txt) to a Hugging Face Space so the
# model is served as a live, public web app.
# ---------------------------------------------------------

import os
from huggingface_hub import HfApi, create_repo

HF_USERNAME = os.getenv("HF_USERNAME", "arya-singh-17")
SPACE_REPO_ID = f"{HF_USERNAME}/tourism-wellness-package-app"
HF_TOKEN = os.getenv("HF_TOKEN")

DEPLOYMENT_DIR = "tourism_project/deployment"

api = HfApi(token=HF_TOKEN)


def push_to_space():
    create_repo(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        space_sdk="docker",
        token=HF_TOKEN,
        exist_ok=True,
        private=False,
    )
    api.upload_folder(
        folder_path=DEPLOYMENT_DIR,
        repo_id=SPACE_REPO_ID,
        repo_type="space",
    )
    print(f"App deployed at: https://huggingface.co/spaces/{SPACE_REPO_ID}")


if __name__ == "__main__":
    push_to_space()
