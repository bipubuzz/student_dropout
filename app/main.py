import json
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
model = joblib.load(BASE / "model.joblib")
THRESHOLD = json.loads((BASE / "config.json").read_text())["threshold"]

CAT_COLS = ["Gender", "Internet_Access", "Part_Time_Job", "Scholarship",
            "Semester", "Department", "Parental_Education"]

app = FastAPI(title="Student Dropout Predictor")


class Student(BaseModel):
    Age: float = Field(ge=16, le=45)
    Gender: Literal["Male", "Female"]
    Family_Income: Optional[float] = Field(default=None, ge=0)
    Internet_Access: Literal["Yes", "No"]
    Study_Hours_per_Day: Optional[float] = Field(default=None, ge=0, le=24)
    Attendance_Rate: float = Field(ge=0, le=100)
    Assignment_Delay_Days: int = Field(ge=0)
    Travel_Time_Minutes: float = Field(ge=0)
    Part_Time_Job: Literal["Yes", "No"]
    Scholarship: Literal["Yes", "No"]
    Stress_Index: Optional[float] = Field(default=None, ge=0, le=10)
    GPA: float = Field(ge=0, le=4)
    Semester_GPA: float = Field(ge=0, le=4)
    Semester: Literal["Year 1", "Year 2", "Year 3", "Year 4"]
    Department: Literal["Arts", "Business", "CS", "Engineering", "Science"]
    Parental_Education: Optional[Literal["High School", "Bachelor", "Master", "PhD"]] = None


def explain(df: pd.DataFrame, given: dict) -> dict:
    """Per-feature push on the risk score (Logistic Regression: value x weight).
    Positive = raises risk, negative = lowers it. Blank inputs are skipped."""
    prep = model.named_steps["prep"]
    clf = model.named_steps["model"]
    if not hasattr(clf, "coef_"):
        return {"risk": [], "protective": []}

    x = np.asarray(prep.transform(df))[0]
    names = prep.get_feature_names_out()
    totals = {}
    for n, c in zip(names, x * clf.coef_[0]):
        base = n.split("__", 1)[1]
        if base.startswith("missingindicator_"):
            base = base[len("missingindicator_"):]
        else:
            for col in CAT_COLS:
                if base.startswith(col + "_"):
                    base = col
                    break
        totals[base] = totals.get(base, 0.0) + float(c)

    items = [
        {"feature": k, "impact": round(v, 3), "value": given.get(k)}
        for k, v in totals.items()
        if given.get(k) is not None and k not in ("Gender", "Semester", "Department") and abs(v) >= 0.05
    ]
    items.sort(key=lambda i: i["impact"], reverse=True)
    return {
        "risk": [i for i in items if i["impact"] > 0][:5],
        "protective": [i for i in reversed(items) if i["impact"] < 0][:4],
    }


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/predict")
def predict(student: Student):
    given = student.model_dump()
    row = {k: (np.nan if v is None else v) for k, v in given.items()}
    df = pd.DataFrame([row])
    df[CAT_COLS] = df[CAT_COLS].astype(object)

    prob = float(model.predict_proba(df)[0, 1])
    flagged = prob >= THRESHOLD
    return {
        "dropout_probability": round(prob, 3),
        "flagged_at_risk": bool(flagged),
        "risk_level": "high" if prob >= 0.75 else "medium" if prob >= 0.35 else "low",
        "threshold_used": round(THRESHOLD, 3),
        "factors": explain(df, given),
    }