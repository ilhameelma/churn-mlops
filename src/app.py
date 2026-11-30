import json, os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
SEUIL = float(os.getenv("SEUIL", "0.5"))
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    meta = MODEL_PATH.with_name("meta.json")
    state["version"] = json.loads(meta.read_text())["version"] if meta.exists() else "inconnue"
    yield
    state.clear()


app = FastAPI(title="Churn API", version="1.0", lifespan=lifespan)


class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")
    anciennete_mois: int = Field(ge=0, le=120)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Oriental", "Centre", "Sud", "Nord"]
    charges_mensuelles: float = Field(ge=0, le=1000)
    data_go_mois: float = Field(ge=0, le=500)
    nb_appels_service_client: int = Field(ge=0, le=50)


class Prediction(BaseModel):
    probabilite: float
    classe: int
    version_modele: str


@app.get("/health")
def health():
    return {"status": "ok", "model_version": state["version"]}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    X = pd.DataFrame([client.model_dump()])
    p = float(state["model"].predict_proba(X)[0, 1])
    return Prediction(probabilite=p, classe=int(p >= SEUIL), version_modele=state["version"])

@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(clients: list[Client]):
    if not 1 <= len(clients) <= 1000:
        raise HTTPException(status_code=422, detail="Le lot doit contenir entre 1 et 1000 clients")
    X = pd.DataFrame([c.model_dump() for c in clients])
    probas = state["model"].predict_proba(X)[:, 1]
    return [
        Prediction(probabilite=float(p), classe=int(p >= SEUIL), version_modele=state["version"])
        for p in probas
    ]
