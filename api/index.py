from pathlib import Path
import json
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "classic" / "best_classic_pipeline.joblib",
    BASE_DIR / "models" / "svm" / "best_classic_pipeline.joblib",
    BASE_DIR / "models" / "best_classic_pipeline.joblib",
]
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

MAX_BATCH_SIZE = 100

app = FastAPI(title="Analisis Sentimen DANA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_model_bundle():
    model_path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if model_path is None:
        return None, [], {}, None

    loaded = joblib.load(model_path)
    if isinstance(loaded, dict):
        pipeline_obj = loaded.get("pipeline")
        classes_list = list(loaded.get("classes") or getattr(pipeline_obj, "classes_", []))
        bias_map = loaded.get("bias") or {}
        name = loaded.get("model_name") or model_path.name
        return pipeline_obj, classes_list, bias_map, name

    classes_list = list(getattr(loaded, "classes_", []))
    return loaded, classes_list, {}, model_path.name


pipeline, model_classes, model_bias, model_name = _load_model_bundle()
MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), MODEL_CANDIDATES[0])


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[dict] = Field(default_factory=list)


def _predict_single(text: str) -> dict:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model best_classic_pipeline.joblib belum termuat.")

    pred = str(pipeline.predict([text])[0])
    probabilities = []
    if hasattr(pipeline, "predict_proba"):
        raw_probs = pipeline.predict_proba([text])[0]
        classes = model_classes or list(getattr(pipeline, "classes_", [pred]))
        probabilities = sorted(
            [{"label": str(c), "probability": round(float(p) * 100, 2)} for c, p in zip(classes, raw_probs)],
            key=lambda x: x["probability"],
            reverse=True,
        )
    else:
        probabilities = [{"label": pred, "probability": 100.0}]

    margin = (
        round(probabilities[0]["probability"] - probabilities[1]["probability"], 2)
        if len(probabilities) >= 2
        else 100.0
    )
    return {
        "sentiment": pred,
        "probabilities": probabilities,
        "confidence_margin": margin,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": pipeline is not None,
        "model_name": model_name,
        "model_path": str(MODEL_PATH.relative_to(BASE_DIR)) if MODEL_PATH.exists() else None,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Teks ulasan tidak boleh kosong.")
    return _predict_single(text)


@app.post("/api/predict/batch")
def predict_batch(req: BatchPredictRequest):
    cleaned = [t.strip() for t in req.texts if t and t.strip()]
    if not cleaned:
        raise HTTPException(status_code=400, detail="Daftar teks batch kosong.")
    results = [_predict_single(t) for t in cleaned[:MAX_BATCH_SIZE]]
    return {"count": len(results), "results": results}


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    total = len(req.history)
    pos = sum(1 for h in req.history if h.get("sentiment") == "Positif")
    neg = sum(1 for h in req.history if h.get("sentiment") == "Negatif")
    return {
        "reply": f"Ringkasan sesi: {total} ulasan (Positif: {pos}, Negatif: {neg}). Gunakan 'Uji: <teks>' untuk prediksi."
    }


@app.get("/api/metrics")
def get_metrics():
    data = {}
    if OUTPUTS_DIR.exists():
        for file_path in OUTPUTS_DIR.glob("*.json"):
            try:
                data[file_path.stem] = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return data


@app.get("/api/figures-list")
def get_figures_list():
    evaluation = []
    eda = []
    if FIGURES_DIR.exists():
        for p in sorted(FIGURES_DIR.rglob("*.png")):
            rel = "/" + p.relative_to(BASE_DIR).as_posix()
            if "eda" in p.parts:
                eda.append(rel)
            else:
                evaluation.append(rel)
    return {"evaluation": evaluation, "eda": eda}
