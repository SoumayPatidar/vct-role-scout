# server.py: FastAPI endpoint for the VCT role scout model
# run from the server folder with: uvicorn server:app --reload
# then open http://127.0.0.1:8000/docs
# Soumay Patidar | DATS 6401 Final Project

import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="VCT Role Scout API",
    description="Takes a Valorant player's stats from one event and says which kind of player "
                "those stats look like (Duelist, Sentinel, or Utility = Initiator/Controller), "
                "how sure the model is, and which pro players have the most similar stats.",
)

# load the model once at startup
folder = Path(__file__).resolve().parent / "model"
bundle = joblib.load(folder / "role_model.joblib")
model = bundle["model"]
FEATURES = bundle["features"]
GROUPS = bundle["groups"]
GROUP_OF = bundle["group_of"]
scaler = bundle["scaler"]
pros = bundle["pros"]
with open(folder / "metrics.json") as f:
    metrics = json.load(f)
if bundle.get("sklearn_version") != sklearn.__version__:
    print(f"WARNING: the model was saved with scikit-learn {bundle.get('sklearn_version')} but "
          f"{sklearn.__version__} is installed. If predictions look wrong, run python train_model.py again.")

# where most players fall (1st to 99th percentile of the training data), used to warn about odd inputs
NORMAL_RANGE = {
    "Average Combat Score": (138, 292), "Kills:Deaths": (0.62, 1.62), "KAST %": (57, 83),
    "Average Damage Per Round": (89, 181), "Kills Per Round": (0.47, 1.02), "Assists Per Round": (0.11, 0.49),
    "First Kills Per Round": (0.009, 0.249), "First Deaths Per Round": (0.01, 0.213), "Headshot %": (13, 38),
}


#  request / response schemas
class PlayerStats(BaseModel):
    """a player's stats from one event, the same columns as on vlr.gg"""
    acs: float = Field(..., ge=0, le=500, description="Average combat score")
    kd: float = Field(..., ge=0, le=5, description="Kills / deaths")
    kast: float = Field(..., ge=0, le=100, description="KAST %")
    adr: float = Field(..., ge=0, le=300, description="Average damage per round")
    kpr: float = Field(..., ge=0, le=2, description="Kills per round")
    apr: float = Field(..., ge=0, le=1.5, description="Assists per round")
    fkpr: float = Field(..., ge=0, le=1, description="First kills per round")
    fdpr: float = Field(..., ge=0, le=1, description="First deaths per round")
    hs: float = Field(..., ge=0, le=100, description="Headshot %")
    exclude: str | None = Field(None, description="Optional player name to leave out of the similar pros")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"acs": 244, "kd": 1.25, "kast": 72, "adr": 158, "kpr": 0.86,
                 "apr": 0.2, "fkpr": 0.15, "fdpr": 0.09, "hs": 27}
            ]
        }
    }


class SimilarPro(BaseModel):
    player: str
    team: str
    year: int
    role: str
    group: str
    distance: float
    stats: dict


class RolePrediction(BaseModel):
    """what the server sends back"""
    predicted_group: str
    probabilities: dict
    confidence: str
    second_choice: str
    test_accuracy_at_this_confidence: float
    warnings: list
    similar_pros: list[SimilarPro]


def to_row(s: PlayerStats):
    values = [s.acs, s.kd, s.kast, s.adr, s.kpr, s.apr, s.fkpr, s.fdpr, s.hs]
    return pd.DataFrame([values], columns=FEATURES)


def accuracy_in_testing(prob):
    # how often the model was right in testing when it was this sure (from the calibration table)
    for row in metrics["calibration"]:
        low, high = row["bin"].strip("(]").split(",")
        if float(low) < prob <= float(high):
            return row["accuracy"]
    return metrics["forest_accuracy"]


# endpoints
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "features": FEATURES}


@app.get("/model-info")
def model_info():
    # everything the client needs to show how good (and how bad) the model is
    return {"model_type": type(model).__name__, "features": FEATURES, "groups": GROUPS, **metrics}


@app.post("/predict", response_model=RolePrediction)
def predict(stats: PlayerStats):
    row = to_row(stats)

    probs = pd.Series(model.predict_proba(row)[0], index=model.classes_)[GROUPS]
    ranked = probs.sort_values(ascending=False)
    top, second = ranked.index[0], ranked.index[1]
    top_p, gap = ranked.iloc[0], ranked.iloc[0] - ranked.iloc[1]

    if gap < 0.10:
        confidence = "Unclear"
    elif top_p >= 0.8:
        confidence = "High"
    elif top_p >= 0.6:
        confidence = "Medium"
    else:
        confidence = "Low"

    warnings = []
    for f in FEATURES:
        low, high = NORMAL_RANGE[f]
        v = row[f].iloc[0]
        if v < low or v > high:
            warnings.append(f"{f} = {v} is outside what 98% of pro players have ({low} to {high}). "
                            "The prediction is less reliable.")
    if stats.fkpr > stats.kpr:
        warnings.append("First kills per round is higher than kills per round, check the numbers.")

    # 5 pro players with the closest stats (distance after putting every stat on the same scale)
    pro_scaled = scaler.transform(pros[FEATURES])
    me = scaler.transform(row)
    dist = np.sqrt(((pro_scaled - me) ** 2).sum(axis=1))
    candidates = pros.assign(distance=dist)
    if stats.exclude:
        candidates = candidates[candidates["Player"].str.lower() != stats.exclude.lower()]
    nearest = candidates.nsmallest(5, "distance")
    similar = [SimilarPro(player=r.Player, team=r.Team, year=int(r.year), role=r.Role, group=GROUP_OF[r.Role],
                          distance=round(float(r.distance), 2),
                          stats={f: round(float(v), 3) for f, v in zip(FEATURES, nearest.loc[r.Index, FEATURES])})
               for r in nearest.itertuples()]

    return RolePrediction(
        predicted_group=top,
        probabilities={r: round(float(p), 3) for r, p in probs.items()},
        confidence=confidence,
        second_choice=second,
        test_accuracy_at_this_confidence=accuracy_in_testing(top_p),
        warnings=warnings,
        similar_pros=similar,
    )
