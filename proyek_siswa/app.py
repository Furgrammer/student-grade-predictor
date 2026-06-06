from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

from proyek_siswa.config import MODEL_PATHS

# Initialize FastAPI app
app = FastAPI(
    title="API Prediksi Kelulusan Siswa",
    description="API untuk memprediksi kelulusan siswa berdasarkan jam belajar menggunakan model machine learning.",
    version="1.0.0",
)


# Define data input structure using Pydantic (Request schema)
class SiswaInput(BaseModel):
    jam_belajar: float


# Load the model at startup
MODEL_TYPE = "decision_tree"  # Default model type, can be changed as needed
model_path = MODEL_PATHS[MODEL_TYPE]

if not model_path.exists():
    raise FileNotFoundError(
        f"Model {MODEL_TYPE} tidak ditemukan di {model_path}. Pastikan untuk menjalankan script pelatihan (train.py) terlebih dahulu."
    )

model = joblib.load(model_path)


# Path 1: Check Server status (Endpoint: GET /)
@app.get("/")
def read_root():
    return {"status": "online", "message": "API Prediksi Kelulusan Siswa siap digunakan!"}


# Path 2: Predict Kelulusan (Endpoint: POST /predict)
@app.post("/predict")
def predict_kelulusan(data: SiswaInput):
    try:
        if data.jam_belajar < 0:
            raise HTTPException(status_code=400, detail="Jam belajar tidak boleh negatif.")

        df_input = pd.DataFrame([[data.jam_belajar]], columns=["jam_belajar"])

        hasil_prediksi = model.predict(df_input)[0]

        return {
            "model_used": MODEL_TYPE,
            "jam_belajar": data.jam_belajar,
            "stauts_kelulusan": hasil_prediksi.upper(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
