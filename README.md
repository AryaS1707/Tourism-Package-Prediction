# Tourism Package Prediction — MLOps Pipeline

An end-to-end MLOps pipeline for **"Visit with Us"**, a travel company predicting which customers are likely to purchase their new **Wellness Tourism Package**, so sales teams can target outreach more efficiently instead of contacting customers at random.

## Overview

This project automates the full machine learning lifecycle — from raw data to a live, public prediction app — using:

- **Hugging Face Hub** for versioned dataset and model storage
- **MLflow** for experiment tracking and hyperparameter tuning
- **GitHub Actions** for CI/CD automation
- **Docker + Streamlit** for deployment, hosted on Hugging Face Spaces

## Pipeline Stages

1. **Data Registration** — raw customer data is uploaded to a Hugging Face dataset repo as the single source of truth.
2. **Data Preparation** — the dataset is cleaned (label normalization, deduplication, identifier removal), split into train/test sets, and pushed back to the dataset repo.
3. **Model Building** — Random Forest, Gradient Boosting, and XGBoost are tuned via `GridSearchCV`, with every run logged to MLflow. The best model is registered to the Hugging Face Model Hub.
4. **Deployment** — a Streamlit app loads the registered model and serves live predictions, packaged in a Docker container and hosted on Hugging Face Spaces.
5. **CI/CD** — a GitHub Actions workflow (`.github/workflows/pipeline.yml`) chains all four stages together, triggering automatically on every push to `main`.

## Best Model

**XGBoost** — tuned via `GridSearchCV`, selected for the highest F1-score and ROC-AUC on the held-out test set.

| Metric | Score |
|---|---|
| Accuracy | 0.914 |
| Precision | 0.864 |
| Recall | 0.658 |
| F1-score | 0.747 |
| ROC-AUC | 0.948 |

## Repository Structure

tourism_project/

├── data/                   # Raw and processed (train/test) datasets

├── model_building/         # Data prep, training scripts, and model artifacts

├── deployment/             # Dockerfile, Streamlit app, hosting script

├── .github/workflows/      # GitHub Actions CI/CD pipeline

└── requirements.txt        # Dependencies for the Actions pipeline


## Links

- **Live App:** _https://huggingface.co/spacesarya-singh-17/tourism-wellness-package-app_
- **Dataset:** _https://huggingface.co/datasets/arya-singh-17/tourism-wellness-package-dataset_
- **Model:** _https://huggingface.co/arya-singh-17/tourism-wellness-package-model_
