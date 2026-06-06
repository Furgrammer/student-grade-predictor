from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer
import pandas as pd
import joblib

from proyek_siswa.config import MODELS_DIR, PROCESSED_DATA_DIR, MODEL_PATHS

app = typer.Typer()


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    features_path: Path = PROCESSED_DATA_DIR / "test_features.csv",
    # model_path: Path = MODELS_DIR / "model_logreg_siswa.joblib",
    predictions_path: Path = PROCESSED_DATA_DIR / "test_predictions.csv",
    model_type: str = typer.Option(
        "decision_tree",
        help="Type of model to use for prediction (e.g., 'logreg' or 'decision_tree')",
    ),
    # -----------------------------------------
):
    logger.info(f"Using {model_type} model for prediction...")

    if model_type not in MODEL_PATHS:
        logger.error(
            f"Unsupported model type: {model_type}. Please choose from {list(MODEL_PATHS.keys())}."
        )
        return
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info(f"Loading {model_type} model...")

    model_path = MODEL_PATHS[model_type]

    if not model_path.exists():
        logger.error(
            f"Model file not found at {model_path}. Please run the training script (train.py) first."
        )
        return

    model = joblib.load(model_path)
    logger.success(f"Model {model_type} loaded successfully to memory.")

    print("\n" + "=" * 40)
    print("      SISTEM PREDIKSI KELULUSAN SISWA      ")
    print("=" * 40)

    while True:
        try:
            input_jam = input(
                "Masukkan total jam belajar siswa seminggu (atau ketik 'keluar' untuk keluar): "
            )
            if input_jam.lower() == "keluar":
                logger.info("Terima kasih telah menggunakan sistem prediksi.")
                return
            jam_belajar = float(input_jam)
            df_input = pd.DataFrame([[jam_belajar]], columns=["jam_belajar"])
            prediksi = model.predict(df_input)[0]
            print(
                f"Hasil Prediksi Model [{model_type}]: Siswa diprediksi akan **{prediksi.upper()}**!"
            )
        except ValueError:
            logger.error("Input tidak valid. Silakan masukkan angka yang benar.")

        # -----------------------------------------


if __name__ == "__main__":
    app()
