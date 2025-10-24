from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib, json, numpy as np
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from app.model_registry import latest_run_dir
from app.instrumentation import PRED_COUNT, PRED_LAT, setup_logging, timed
from src.schema import IrisIn

app = FastAPI(title="MLOps MiniDeploy")
setup_logging()

def load_latest():
    run_dir = latest_run_dir("models")
    if not run_dir:
        raise RuntimeError("No model artifacts found. Run training first.")
    model = joblib.load(run_dir/"model.pkl")
    scaler = joblib.load(run_dir/"scaler.pkl")
    feature_names = json.loads((run_dir/"feature_names.json").read_text())
    return model, scaler, feature_names, run_dir.name

@app.get("/health")
def health():
    return {"status":"ok"}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/predict")
def predict(x: IrisIn):
    try:
        model, scaler, feats, run_id = load_latest()
    except Exception as e:
        raise HTTPException(500, str(e))

    arr = np.array([[x.sepal_length, x.sepal_width, x.petal_length, x.petal_width]])
    with timed() as t:
        xs = scaler.transform(arr)
        pred = model.predict(xs).tolist()[0]
    PRED_COUNT.inc(); PRED_LAT.observe(t.elapsed)
    return {"run_id": run_id, "prediction": int(pred)}
