from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
import joblib

from proyek_siswa.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, MODEL_PATHS

app = typer.Typer()


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    # raw_data_path: Path = RAW_DATA_DIR / "nilai_siswa.csv",
    features_path: Path = PROCESSED_DATA_DIR / "features.csv",
    labels_path: Path = PROCESSED_DATA_DIR / "labels.csv",
    model_path: Path = MODELS_DIR / "model_logreg_siswa.joblib",
    model_type: str = typer.Option(
        "decision_tree", help="Type of model to train (e.g., 'logreg' or 'decision_tree')"
    ),
    # -----------------------------------------
):
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info(f"Training {model_type} model...")

    # Load the raw data
    if not features_path.exists() or not labels_path.exists():
        logger.error(f"Features or labels file not found at {features_path} or {labels_path}")
        return

    X = pd.read_csv(features_path)
    y = pd.read_csv(labels_path).values.ravel()  # Assuming labels are in a single column

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    logger.info(
        f"Data split into training and testing sets. Training size: {len(X_train)}, Testing size: {len(X_test)}"
    )

    # Train the model
    if model_type == "logreg":
        model = LogisticRegression()
    elif model_type == "decision_tree":
        model = DecisionTreeClassifier(random_state=42)
    else:
        logger.error(
            f"Unsupported model type: {model_type}. Please choose 'logreg' or 'decision_tree'."
        )
        return

    for _ in tqdm(range(1), desc="Training model"):
        model.fit(X_train, y_train)

    logger.success(f"Model {model_type} training complete.")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"Model accuracy on test set: {accuracy * 100:.2f}%")

    # Save the model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving model to {model_path}...")

    output_path = MODEL_PATHS[model_type]

    joblib.dump(model, output_path)
    logger.success(f"Model {model_type} training complete and saved at {output_path}.")
    # -----------------------------------------


if __name__ == "__main__":
    app()
