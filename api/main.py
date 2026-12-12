from __future__ import annotations

import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.text_utils import clean_text

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))


class Task(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    description: str = Field(default="", max_length=20000)
    project: str = Field(default="unknown", max_length=100)


class Prediction(BaseModel):
    story_points: int
    probabilities: dict[str, float]


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    elapsed_ms: float


def load_artifact(path: Path = MODEL_PATH) -> dict:
    art = joblib.load(path)
    return {"model": art["model"], "features": art["features"]}


def task_frame(tasks: list[Task]) -> pd.DataFrame:
    rows = []
    for t in tasks:
        title = clean_text(t.title)
        desc = clean_text(t.description)
        rows.append({
            "text": f"{title} {desc}".strip(),
            "title_len": len(title),
            "desc_len": len(desc),
            "text_words": len(f"{title} {desc}".split()),
            "has_description": int(len(desc) > 0),
            "project": t.project,
        })
    return pd.DataFrame(rows)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.artifact = load_artifact()
    except FileNotFoundError:
        app.state.artifact = None
    yield


app = FastAPI(title="Sprint Estimator API", version="1.0.0", lifespan=lifespan)


def _predict(art: dict, tasks: list[Task]) -> list[Prediction]:
    df = task_frame(tasks)
    model = art["model"]
    probas = model.predict_proba(df)
    classes = model.classes_
    out = []
    for row in probas:
        best = int(classes[row.argmax()])
        out.append(Prediction(
            story_points=best,
            probabilities={str(int(c)): round(float(p), 4) for c, p in zip(classes, row)},
        ))
    return out


@app.get("/health")
def health() -> dict:
    loaded = app.state.artifact is not None
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}


@app.post("/predict", response_model=Prediction)
def predict(task: Task) -> Prediction:
    if app.state.artifact is None:
        raise HTTPException(503, "модель не загружена")
    return _predict(app.state.artifact, [task])[0]


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(tasks: list[Task]) -> BatchResponse:
    if app.state.artifact is None:
        raise HTTPException(503, "модель не загружена")
    if not tasks:
        raise HTTPException(422, "пустой список задач")
    if len(tasks) > 1000:
        raise HTTPException(422, "максимум 1000 задач за запрос")
    t0 = time.perf_counter()
    preds = _predict(app.state.artifact, tasks)
    elapsed = (time.perf_counter() - t0) * 1000
    return BatchResponse(predictions=preds, elapsed_ms=elapsed)
