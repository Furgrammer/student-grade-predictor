from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer

import pandas as pd

from proyek_siswa.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    input_path: Path = RAW_DATA_DIR / "nilai_siswa_kotor.csv",
    output_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
    processed_features_path: Path = PROCESSED_DATA_DIR / "features.csv",
    processed_labels_path: Path = PROCESSED_DATA_DIR / "labels.csv",
    # ----------------------------------------------
):
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info("Processing Data Cleaning & Preprocessing...")

    if not input_path.exists():
        logger.error(f"Input file {input_path} does not exist.")
        return

    df = pd.read_csv(input_path)
    logger.info(f"Loaded dataset with {len(df)} rows and {len(df.columns)} columns.")

    df_filtered = df[
        (df["nilai_ujian"] >= 0)
        & (df["nilai_ujian"] <= 100)
        & ((df["jam_belajar"] <= 24) | (df["jam_belajar"].isnull()))
    ].copy()

    rata_rata_jam_belajar = df_filtered["jam_belajar"].mean()
    df_filtered["jam_belajar"] = df_filtered["jam_belajar"].fillna(rata_rata_jam_belajar)

    logger.success(f"Cleaned dataset has {len(df_filtered)} rows after filtering.")

    X = df_filtered[["jam_belajar"]]
    y = df_filtered["status_lulus"]

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    X.to_csv(processed_features_path, index=False)
    y.to_csv(processed_labels_path, index=False)

    logger.success(f"Processed features saved to -> {processed_features_path}")
    logger.success(f"Processed labels saved to -> {processed_labels_path}")
    # -----------------------------------------


if __name__ == "__main__":
    app()
