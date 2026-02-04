from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
META_PATH = ROOT_DIR / "models" / "metadata.json"
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="Credit Fraud Detection")


class PredictRequest(BaseModel):
    features: Optional[Dict[str, float]] = None
    values: Optional[List[float]] = None


class PredictResponse(BaseModel):
    score: float
    label: int
    threshold: float


class BatchResponse(BaseModel):
    count: int
    threshold: float
    results: List[Dict[str, Any]]


class ModelStore:
    def __init__(self) -> None:
        self.model = None
        self.feature_names: List[str] = []

    def load(self) -> None:
        if not MODEL_PATH.exists() or not META_PATH.exists():
            self.model = None
            self.feature_names = []
            return
        self.model = joblib.load(MODEL_PATH)
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.feature_names = meta.get("feature_names", [])

    def ensure_ready(self) -> None:
        if self.model is None or not self.feature_names:
            raise HTTPException(
                status_code=503,
                detail="Model not found. Train the model first.",
            )


store = ModelStore()


@app.on_event("startup")
def startup() -> None:
    store.load()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/features")
def features() -> Dict[str, List[str]]:
    store.ensure_ready()
    return {"feature_names": store.feature_names}


@app.post("/predict", response_model=PredictResponse)
def predict(
    payload: PredictRequest,
    threshold: float = Query(0.5, ge=0.0, le=1.0),
) -> PredictResponse:
    store.ensure_ready()
    if payload.features is None and payload.values is None:
        raise HTTPException(status_code=400, detail="Provide features or values.")

    if payload.features is not None:
        missing = [f for f in store.feature_names if f not in payload.features]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing features: {', '.join(missing)}",
            )
        row = {f: payload.features[f] for f in store.feature_names}
        frame = pd.DataFrame([row])
    else:
        if len(payload.values) != len(store.feature_names):
            raise HTTPException(
                status_code=400,
                detail="Values length does not match feature count.",
            )
        frame = pd.DataFrame([payload.values], columns=store.feature_names)

    score = float(store.model.predict_proba(frame)[0][1])
    label = int(score >= threshold)
    return PredictResponse(score=score, label=label, threshold=threshold)


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.0, le=1.0),
) -> BatchResponse:
    store.ensure_ready()
    content = await file.read()
    try:
        frame = pd.read_csv(BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid CSV file.") from exc

    if "Class" in frame.columns:
        frame = frame.drop(columns=["Class"])

    missing = [f for f in store.feature_names if f not in frame.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {', '.join(missing)}",
        )

    frame = frame[store.feature_names]
    scores = store.model.predict_proba(frame)[:, 1]
    results = [
        {"index": int(idx), "score": float(score), "label": int(score >= threshold)}
        for idx, score in zip(frame.index, scores)
    ]
    return BatchResponse(count=len(results), threshold=threshold, results=results)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

