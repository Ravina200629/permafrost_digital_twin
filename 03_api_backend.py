import os
import shutil
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from piml_hybrid_pipeline import run_hybrid_pipeline, predict_single_live

app = FastAPI(title="Permafrost AIoT Digital Twin API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("data/uploads", exist_ok=True)
PREDICTIONS_CSV = "data/hybrid_predictions_output.csv"
latest_live_reading = {}


class LiveSensorInput(BaseModel):
    Temperature_C: float
    EC_uS_cm: float
    TDS_ppm: float
    Turbidity_NTU: float


@app.get("/")
def serve_dashboard():
    return FileResponse("dashboard/index.html")


@app.get("/api/predictions")
def get_predictions():
    if not os.path.exists(PREDICTIONS_CSV):
        return []
    df = pd.read_csv(PREDICTIONS_CSV)
    return df.to_dict(orient="records")


@app.post("/api/predict-live")
def predict_live(sensor: LiveSensorInput):
    global latest_live_reading
    result = predict_single_live(
        sensor.Temperature_C,
        sensor.EC_uS_cm,
        sensor.TDS_ppm,
        sensor.Turbidity_NTU,
    )
    latest_live_reading = result
    return result


@app.get("/api/latest-live")
def get_latest_live():
    return latest_live_reading


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    save_path = os.path.join("data/uploads", file.filename)
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    out_df = run_hybrid_pipeline(save_path)
    return {
        "message": f"Successfully trained Hybrid PIML model on {file.filename} ({len(out_df)} predictions)!",
        "records": out_df.to_dict(orient="records"),
    }