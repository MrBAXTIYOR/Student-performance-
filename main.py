"""
Talabalar muvaffaqiyatini bashorat qilish uchun FastAPI backend.

Ishga tushirish:
    uvicorn main:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Sozlamalar
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "linear_regression_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
INDEX_PATH = BASE_DIR / "index.html"

# Scaler va model aynan shu tartibda o'qitilgan. TARTIBNI O'ZGARTIRMANG!
FEATURE_NAMES = [
    "Hours Studied",
    "Previous Scores",
    "Extracurricular Activities",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]

# Natija darajalari (frontend ham shu qiymatlarga tayanadi)
LOW_THRESHOLD = 50   # shundan past  -> "low"  (qizil ogohlantirish)
HIGH_THRESHOLD = 85  # shundan yuqori -> "high" (tabrik va salyut)

# Yuklangan obyektlar shu yerda saqlanadi
ml: dict = {}


# --------------------------------------------------------------------------
# Ilova hayot sikli: modellar server ishga tushganda bir marta yuklanadi
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    for path in (MODEL_PATH, SCALER_PATH):
        if not path.exists():
            raise RuntimeError(
                f"Fayl topilmadi: {path}. "
                "'models' papkasida .pkl fayllar borligini tekshiring."
            )

    ml["model"] = joblib.load(MODEL_PATH)
    ml["scaler"] = joblib.load(SCALER_PATH)

    # Scaler xususiyat nomlari bilan o'qitilgan bo'lsa, shu nomlarni ishlatamiz,
    # aks holda yuqoridagi ro'yxatni.
    ml["features"] = list(
        getattr(ml["scaler"], "feature_names_in_", FEATURE_NAMES)
    )
    yield
    ml.clear()


app = FastAPI(
    title="Student Performance Predictor",
    description="Talabaning imtihon ballini Linear Regression modeli orqali bashorat qiladi.",
    version="1.0.0",
    lifespan=lifespan,
)

# --------------------------------------------------------------------------
# CORS: frontend boshqa manzildan (masalan, Live Server :5500 yoki file://)
# ochilganda ham API ga so'rov yubora olishi uchun.
# Diqqat: allow_origins=["*"] bilan allow_credentials=True birga ishlamaydi,
# shuning uchun cookie ishlatilmagani uchun False qoldirilgan.
# Production uchun ["*"] o'rniga o'z domeningizni yozing.
# --------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Ma'lumot modellari (kirish va chiqish)
# --------------------------------------------------------------------------
class StudentInput(BaseModel):
    hours_studied: float = Field(..., ge=1, le=10, description="Dars qilish soati (1-10)")
    previous_scores: float = Field(..., ge=10, le=100, description="Avvalgi ball (10-100)")
    extracurricular_activities: Literal[0, 1] = Field(
        ..., description="To'garaklar: 1 - Ha, 0 - Yo'q"
    )
    sleep_hours: float = Field(..., ge=4, le=10, description="Uyqu soati (4-10)")
    sample_papers_practiced: int = Field(
        ..., ge=0, le=10, description="Yechilgan namunaviy testlar soni (0-10)"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "hours_studied": 7,
                "previous_scores": 75,
                "extracurricular_activities": 1,
                "sleep_hours": 7,
                "sample_papers_practiced": 5,
            }
        }
    }


class PredictionOut(BaseModel):
    prediction: float = Field(..., description="Bashorat qilingan ball (0-100 oralig'iga keltirilgan)")
    raw_prediction: float = Field(..., description="Modelning asl chiqishi (kesilmagan)")
    level: Literal["low", "mid", "high"]


# --------------------------------------------------------------------------
# Endpointlar
# --------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def index():
    """Frontend sahifani shu serverning o'zidan ham ochish mumkin."""
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html topilmadi")
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in ml}


@app.post("/predict", response_model=PredictionOut)
def predict(data: StudentInput):
    # 1) Xususiyatlarni model o'qitilgan TARTIBDA joylaymiz
    row = [[
        data.hours_studied,
        data.previous_scores,
        data.extracurricular_activities,
        data.sleep_hours,
        data.sample_papers_practiced,
    ]]
    X = pd.DataFrame(row, columns=ml["features"])

    # 2) Standartlashtirish -> 3) Bashorat
    X_scaled = ml["scaler"].transform(X)
    raw = float(ml["model"].predict(X_scaled)[0])

    # Chiziqli regressiya 0-100 chegarasidan chiqib ketishi mumkin
    score = round(min(max(raw, 0.0), 100.0), 1)

    if score < LOW_THRESHOLD:
        level = "low"
    elif score > HIGH_THRESHOLD:
        level = "high"
    else:
        level = "mid"

    return PredictionOut(prediction=score, raw_prediction=round(raw, 3), level=level)
