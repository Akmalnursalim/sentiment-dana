"""FastAPI serverless entry — Analisis Sentimen DANA.

Inferensi mengikuti artefak final Tahap 4 (Notebook 04 & 09) dan pipeline
verifikasi Notebook 06/08:
    translate_en -> clean_text -> normalize_text -> remove_stopwords
    -> light_stemming -> marker leksikon (zx_*) -> TF-IDF (word / word+char) + classifier
    -> bias OOF (argmax(proba + bias)) -> guard abstain -> threshold confidence.
"""

from __future__ import annotations

import csv
import html
import json
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "classic" / "best_classic_pipeline.joblib",
    BASE_DIR / "models" / "svm" / "best_classic_pipeline.joblib",
    BASE_DIR / "models" / "best_classic_pipeline.joblib",
]
OUTPUTS_DIR = BASE_DIR / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
CONFIG_PATH = OUTPUTS_DIR / "config" / "preprocessing_config.json"
THRESHOLD_PATH = METRICS_DIR / "confidence_threshold.csv"
MANIFEST_PATH = METRICS_DIR / "final_artifact_manifest.json"
RAW_DATA_PATH = BASE_DIR / "dataset" / "raw" / "dana_reviews_1bulan_full.csv"
PUBLIC_DIR = BASE_DIR / "public"

MAX_BATCH_SIZE = 100
DEFAULT_THRESHOLD = 0.75
COVERAGE_TARGET = 0.90

# Heuristik aspek untuk UI (bukan bagian dari model; label "rule-based preview").
ASPECT_RULES = [
    {
        "tag": "QRIS / Pembayaran",
        "keys": ["qris", "bayar", "pembayaran", "scan", "merchant", "edc", "transaksi"],
    },
    {
        "tag": "Top Up / Saldo",
        "keys": [
            "top up", "topup", "saldo", "kepotong", "terpotong", "tarik",
            "transfer", "dana cicil", "cicil", "isi ulang", "refund",
        ],
    },
    {
        "tag": "CS / Respon",
        "keys": ["cs", "customer service", "admin", "balas", "komplain", "live chat", "respon", "tanggapan"],
    },
    {
        "tag": "Bug / Performa",
        "keys": [
            "bug", "error", "eror", "force close", "lemot", "lambat", "loading",
            "update", "login", "otp", "pin", "verifikasi", "crash", "macet",
        ],
    },
    {
        "tag": "Promo / Biaya",
        "keys": ["promo", "cashback", "voucher", "biaya", "admin", "gratis", "diskon", "poin"],
    },
]

FIGURES_ORDER = [
    "final_model_comparison.png",
    "classic_model_comparison.png",
    "confusion_matrix_classic_best.png",
    "confusion_matrix_indobert.png",
    "top_features_classic.png",
    "learning_curve_classic.png",
    "reliability_diagram.png",
    "error_category_distribution.png",
    "label_confidence_distribution.png",
]
FIGURES_EDA_ORDER = [
    "eda/distribusi_rating.png",
    "eda/distribusi_sentimen.png",
    "eda/tren_ulasan_bulanan.png",
    "eda/distribusi_panjang_teks.png",
    "eda/top_kata_ulasan.png",
]
FIGURE_META = {
    "final_model_comparison.png": (
        "Perbandingan Final: Classic Tuned vs IndoBERT Finetuned", "Notebook 06",
    ),
    "classic_model_comparison.png": (
        "Perbandingan F1-Macro Model Klasik (Tuned)", "Notebook 04",
    ),
    "confusion_matrix_classic_best.png": (
        "Confusion Matrix — Model Klasik Terbaik (Tuned)", "Notebook 04",
    ),
    "confusion_matrix_indobert.png": (
        "Confusion Matrix — IndoBERT Finetuned (Tuned)", "Notebook 05",
    ),
    "top_features_classic.png": (
        "Top Fitur per Kelas — Model Klasik Terbaik", "Notebook 04",
    ),
    "learning_curve_classic.png": (
        "Learning Curve — Model Klasik Terbaik (Tuned)", "Notebook 08",
    ),
    "reliability_diagram.png": (
        "Reliability Diagram (Validasi)", "Notebook 08",
    ),
    "error_category_distribution.png": (
        "Distribusi Kategori Error Model Klasik Terbaik", "Notebook 06 & 08",
    ),
    "label_confidence_distribution.png": (
        "Distribusi Confidence Label per Split", "Notebook 07",
    ),
    "eda/distribusi_rating.png": (
        "Distribusi Rating Ulasan Aplikasi DANA", "Notebook 02",
    ),
    "eda/distribusi_sentimen.png": (
        "Distribusi Sentimen Awal Berbasis Rating", "Notebook 02",
    ),
    "eda/tren_ulasan_bulanan.png": (
        "Tren Jumlah Ulasan Bulanan", "Notebook 02",
    ),
    "eda/distribusi_panjang_teks.png": (
        "Distribusi Panjang Ulasan (Jumlah Kata)", "Notebook 02",
    ),
    "eda/top_kata_ulasan.png": (
        "20 Kata Paling Sering Muncul pada Ulasan DANA", "Notebook 02",
    ),
}

TABLE_FILES = {
    "final_comparison": "final_model_comparison.csv",
    "final_selection": "final_model_selection.csv",
    "classic_model_comparison": "classic_model_comparison.csv",
    "indobert_metrics": "indobert_metrics.csv",
    "ablation_lexicon": "ablation_lexicon.csv",
    "calibration_metrics": "calibration_metrics.csv",
    "confidence_threshold": "confidence_threshold.csv",
    "learning_curve": "learning_curve_classic.csv",
    "error_category_summary": "error_category_summary.csv",
    "leakage_check_summary": "leakage_check_summary.csv",
    "robustness_edge_cases": "robustness_edge_cases.csv",
    "robustness_en_consistency": "robustness_en_consistency.csv",
    "neutral_label_source_summary": "neutral_label_source_summary.csv",
    "lexicon_bug_audit": "lexicon_bug_audit.csv",
    "label_audit_summary": "label_audit_summary.csv",
}

app = FastAPI(title="Analisis Sentimen DANA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Sumber tunggal: preprocessing_config.json (Notebook 03) + artefak Tahap 4
# ---------------------------------------------------------------------------
def _load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover
            print(f"Gagal membaca preprocessing_config.json: {exc}")
    return {}


CONFIG = _load_config()
EN_MAP = CONFIG.get("EN_MAP", {})
PHRASE_MAP = CONFIG.get("PHRASE_MAP", {})
POSITIVE_WORDS = set(CONFIG.get("POSITIVE_WORDS", []))
NEGATIVE_WORDS = set(CONFIG.get("NEGATIVE_WORDS", []))
NEUTRAL_WORDS = set(CONFIG.get("NEUTRAL_WORDS", []))
NEGATORS = set(CONFIG.get("NEGATORS", []))
NORMALIZATION_DICT = CONFIG.get("NORMALIZATION_DICT", {})
PROTECTED_WORDS = set(CONFIG.get("PROTECTED_WORDS", []))

_NEG_PHRASE_RE = re.compile(
    r"^(?:not|no|never|cannot|can't|cant|dont|don't|without|unable|failed|nothing)\b"
)
_ALL_PHRASES = sorted(
    set(PHRASE_MAP.keys()),
    key=lambda p: (0 if _NEG_PHRASE_RE.match(p) else 1, -len(p), p),
)
_ALL: dict[str, str] = {}
for _w in NEUTRAL_WORDS:
    _ALL.setdefault(_w.lower(), "netral")
for _w in POSITIVE_WORDS:
    _ALL.setdefault(_w.lower(), "positif")
for _w in NEGATIVE_WORDS:
    _ALL[_w.lower()] = "negatif"
_SORTED_KEYS = sorted(_ALL.keys(), key=len, reverse=True)
_COMBINED = (
    re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(k) for k in _SORTED_KEYS) + r")(?![a-z0-9])"
    )
    if _SORTED_KEYS
    else None
)

STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) - PROTECTED_WORDS
_stemmer = StemmerFactory().create_stemmer()

NEG_RE = re.compile(
    r"\b(?:tidak|bukan|belum|jangan|gak|ga|gk|nggak|ngga|enggak|tdk|gada|kurang|tanpa)\b"
)

_NEG_SLANG = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "tdk": "tidak", "kagak": "tidak", "kaga": "tidak", "ngk": "tidak", "kga": "tidak", "ndak": "tidak",
    "tida": "tidak", "nda": "tidak", "nga": "tidak", "g": "tidak", "gks": "tidak", "gada": "tidak ada",
    "gabisa": "tidak bisa", "gbs": "tidak bisa",
}
CON_RE = re.compile(
    r"\b(?:tapi|namun|tetapi|meskipun|padahal|cuma|cuman|sayang)\b"
)


@lru_cache(maxsize=50000)
def _stem_word(word: str) -> str:
    return _stemmer.stem(word)


# --- Fungsi preprocessing: salinan persis Notebook 03 / 06 / 09 -----------
_REDUP_KEEP = {"tiba tiba", "so so", "begitu begitu"}


def normalize_reduplication(text: str) -> str:
    """Rapikan kata ulang: 'tiba-tiba'/'tiba2' -> 'tiba tiba', 'jelek jelek' -> 'jelek'
    (frasa leksikon yang memang berulang seperti 'tiba tiba', 'so so', 'begitu begitu' dipertahankan)."""
    s = str(text).lower()
    s = re.sub(r"\b([a-z]{3,})\s*-\s*\1\b", r"\1 \1", s)
    s = re.sub(r"\b([a-z]{3,})2\b", r"\1 \1", s)
    toks = s.split()
    out: list[str] = []
    i = 0
    while i < len(toks):
        w = toks[i]
        if i + 1 < len(toks) and toks[i + 1] == w:
            if f"{w} {w}" in _REDUP_KEEP:
                out.append(w)
                i += 1
                continue
            out.append(w)
            while i < len(toks) and toks[i] == w:
                i += 1
            continue
        out.append(w)
        i += 1
    return " ".join(out)


def translate_en(text: str) -> str:
    s = normalize_reduplication(str(text).lower())
    for ph in _ALL_PHRASES:
        if ph in s:
            s = re.sub(r"(?<![a-z])" + re.escape(ph) + r"(?![a-z])", PHRASE_MAP[ph], s)
    toks = re.findall(r"[a-z']+|\d+|[^\sa-z\d]", s)
    out = []
    for w in toks:
        if w in EN_MAP:
            v = EN_MAP[w]
            if v:
                out.append(v)
        else:
            out.append(w)
    return " ".join(out)


def clean_text(text: str) -> str:
    text = html.unescape(str(text)).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: str) -> str:
    return " ".join(NORMALIZATION_DICT.get(w, w) for w in text.split())


def remove_stopwords(text: str) -> str:
    return " ".join(w for w in text.split() if w not in STOPWORDS or w in PROTECTED_WORDS)


def light_stemming(text: str) -> str:
    return " ".join(w if w in PROTECTED_WORDS else _stem_word(w) for w in text.split())


def preprocess_for_svm(text: str) -> str:
    return light_stemming(remove_stopwords(normalize_text(clean_text(text))))


def _collapse(word: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", word)


def _analyze_text(text: str, with_matches: bool = False):
    """Salinan analyze_text Notebook 03/06 (+ opsi daftar match untuk UI)."""
    s = normalize_reduplication(" ".join(_collapse(w) for w in str(text).lower().split()))
    # samakan ragam negasi/slang dengan NORMALIZATION_DICT agar 'kaga/ngk/gabisa' ikut dikenali leksikon
    s = " ".join(_NEG_SLANG.get(w, w) for w in s.split())
    pos = neg = neu = 0
    matches = []
    if _COMBINED is not None:
        for m in _COMBINED.finditer(s):
            phrase = m.group(0)
            cat = _ALL[phrase]
            btoks = re.findall(r"[a-z0-9']+|[.,!?;:]", s[: m.start()])
            window = []
            for t in reversed(btoks):
                if t in ".,!?;:":
                    break
                window.append(t)
                if len(window) >= 3:
                    break
            negated = any(w in NEGATORS for w in window)
            if cat == "positif":
                if negated:
                    neg += 1
                else:
                    pos += 1
            elif cat == "negatif":
                if negated:
                    neu += 1  # 'tidak jelek' / 'gak gagal' -> netral (bukan negatif)
                else:
                    neg += 1
            else:
                if negated:
                    neg += 1
                else:
                    neu += 1
            if with_matches:
                matches.append({"token": phrase, "category": cat, "negated": bool(negated)})
    if re.search(
        r"\b(?:tidak|gak|ga|gk|nggak|bukan)\s+(?:ada\s+)?(?:masalah|kendala|gangguan)\b",
        s,
    ):
        pos += 1
        neg = max(0, neg - 1)
    return pos, neg, neu, matches


def analyze_text(text: str):
    pos, neg, neu, _ = _analyze_text(text)
    return pos, neg, neu


def _marker_tokens(pos: int, neg: int, neu: int, translated: str) -> list[str]:
    """Salinan marker_tokens Notebook 04/09 atas nilai pos/neg/neu."""
    toks: list[str] = []
    if pos + neg + neu == 0:
        toks.append("zx_tanpa_leksikon")
    else:
        if pos > 0:
            toks.append("zx_pos_" + str(min(pos, 4)))
        if neg > 0:
            toks.append("zx_neg_" + str(min(neg, 4)))
        if neu > 0:
            toks.append("zx_neu_" + str(min(neu, 4)))
        if pos > neg and pos > neu:
            toks.append("zx_dom_pos")
        elif neg > pos and neg > neu:
            toks.append("zx_dom_neg")
        elif neu > 0 and pos == 0 and neg == 0:
            toks.append("zx_dom_neu")
        elif pos == neg and pos > 0:
            toks.append("zx_tie")
    if NEG_RE.search(translated):
        toks.append("zx_ada_negasi")
    if CON_RE.search(translated):
        toks.append("zx_ada_kontras")
    if "?" in translated:
        toks.append("zx_tanya")
    return toks


def build_text_aug(raw_text: str) -> str:
    """Salinan build_text_aug Notebook 06/09."""
    translated = translate_en(raw_text)
    text_svm = preprocess_for_svm(translated)
    pos, neg, neu = analyze_text(translated)
    m = " ".join(_marker_tokens(pos, neg, neu, translated))
    return f"{text_svm} {m} {m}".strip()


# ---------------------------------------------------------------------------
# Pemuatan model final + threshold confidence
# ---------------------------------------------------------------------------
def _load_model_bundle():
    model_path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if model_path is None:
        return None, [], {}, None, None

    try:
        loaded = joblib.load(model_path)
    except Exception as exc:  # pragma: no cover
        print(f"Gagal memuat model {model_path}: {exc}")
        return None, [], {}, None, model_path

    if isinstance(loaded, dict):
        pipeline_obj = loaded.get("pipeline")
        classes_list = [
            str(c) for c in (loaded.get("classes") or getattr(pipeline_obj, "classes_", []))
        ]
        bias_map = {str(k): float(v) for k, v in (loaded.get("bias") or {}).items()}
        name = loaded.get("model_name") or model_path.name
        return pipeline_obj, classes_list, bias_map, name, model_path

    classes_list = [str(c) for c in getattr(loaded, "classes_", [])]
    return loaded, classes_list, {}, model_path.name, model_path


pipeline, model_classes, model_bias, model_name, MODEL_PATH = _load_model_bundle()

if pipeline is not None:
    _steps = getattr(pipeline, "named_steps", {})
    _tfidf_step = _steps.get("tfidf")
    if _tfidf_step is None and "feats" in _steps:
        _feats = _steps["feats"]
        if hasattr(_feats, "vocabulary_"):
            _tfidf_step = _feats
        elif hasattr(_feats, "transformer_list"):
            _tfidf_step = dict(_feats.transformer_list).get("word")
    MODEL_VOCAB = set(getattr(_tfidf_step, "vocabulary_", {}).keys())
    CLASSES = [str(c) for c in getattr(pipeline, "classes_", model_classes)]
else:
    MODEL_VOCAB = set()
    CLASSES = model_classes

_HAS_VOCAB = bool(MODEL_VOCAB)


def _load_threshold() -> float:
    if not THRESHOLD_PATH.exists():
        return DEFAULT_THRESHOLD
    try:
        with open(THRESHOLD_PATH, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        valid = [r for r in rows if float(r["coverage"]) >= COVERAGE_TARGET]
        if not valid:
            return DEFAULT_THRESHOLD
        best = max(valid, key=lambda r: float(r["accuracy_covered"]))
        return float(best["threshold"])
    except Exception:
        return DEFAULT_THRESHOLD


CONFIDENCE_THRESHOLD = _load_threshold()


# ---------------------------------------------------------------------------
# Utilitas inferensi
# ---------------------------------------------------------------------------
def _build_features(raw_text: str) -> dict:
    translated = translate_en(raw_text)
    text_svm = preprocess_for_svm(translated)
    pos, neg, neu, matches = _analyze_text(translated, with_matches=True)
    markers = _marker_tokens(pos, neg, neu, translated)
    m = " ".join(markers)
    aug = f"{text_svm} {m} {m}".strip()
    return {
        "aug": aug,
        "translated": translated,
        "text_svm": text_svm,
        "pos": pos,
        "neg": neg,
        "neu": neu,
        "markers": markers,
        "lexicon_matches": matches,
    }


def _detect_aspects(text: str) -> list[str]:
    lower = str(text).lower()
    found = []
    for rule in ASPECT_RULES:
        for key in rule["keys"]:
            if len(key) <= 3 and key.isalpha():
                if re.search(rf"\b{re.escape(key)}\b", lower):
                    found.append(rule["tag"])
                    break
            elif key in lower:
                found.append(rule["tag"])
                break
    return found or ["Umum"]


def _predict_record(text: str) -> dict:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model best_classic_pipeline.joblib belum termuat.")

    t0 = time.perf_counter()
    raw_text = "" if text is None else str(text)
    features = _build_features(raw_text)
    aug = features["aug"]
    words = aug.split()
    clean_words = [w for w in words if not w.startswith("zx_") and re.search(r"[a-z0-9]", w)]
    known_words = [w for w in clean_words if w in MODEL_VOCAB] if _HAS_VOCAB else list(clean_words)

    has_lexicon = (features["pos"] + features["neg"] + features["neu"]) > 0
    reason = None
    if not clean_words and not has_lexicon:
        reason = "input kosong / tidak ada kata bermakna"
    elif _HAS_VOCAB and not known_words and not has_lexicon:
        reason = "tidak ada kosakata yang dikenali model (di luar domain)"

    if hasattr(pipeline, "predict_proba"):
        raw = np.asarray(pipeline.predict_proba([aug])[0], dtype=float)
    else:
        scores = pipeline.decision_function([aug])
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        raw = np.asarray((exp / exp.sum(axis=1, keepdims=True))[0], dtype=float)

    classes = CLASSES or [str(c) for c in range(len(raw))]
    adj = raw + np.array([model_bias.get(c, 0.0) for c in classes], dtype=float)
    pred_idx = int(np.argmax(adj))
    pred_label = classes[pred_idx]
    confidence = float(raw.max())  # sama seperti Notebook 06/08 (raw max)

    probs = sorted(
        [
            {
                "label": c,
                "probability": round(float(p) * 100, 2),
                "probability_raw": round(float(p), 6),
            }
            for c, p in zip(classes, raw)
        ],
        key=lambda x: x["probability_raw"],
        reverse=True,
    )
    margin = (
        round((probs[0]["probability_raw"] - probs[1]["probability_raw"]) * 100, 2)
        if len(probs) >= 2
        else 100.0
    )

    if reason:
        status, sentiment = "abstain", "tidak_diketahui"
    elif confidence < CONFIDENCE_THRESHOLD:
        status, sentiment = "needs_review", "ragu_perlu_review"
    else:
        status, sentiment = "ok", pred_label

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "text": raw_text,
        "sentiment": sentiment,                 # label final (termasuk guard/threshold)
        "predicted_sentiment": pred_label,      # argmax(proba + bias OOF)
        "status": status,                       # ok | needs_review | abstain
        "reason": reason,
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100, 2),
        "confidence_margin": margin,
        "threshold": CONFIDENCE_THRESHOLD,
        "probabilities": probs,
        "bias": model_bias,
        "aspects": _detect_aspects(raw_text),
        "preprocessed": aug,
        "translated": features["translated"],
        "text_svm": features["text_svm"],
        "lexicon": {
            "pos": features["pos"],
            "neg": features["neg"],
            "neut": features["neu"],
        },
        "markers": features["markers"],
        "lexicon_matches": features["lexicon_matches"],
        "known_tokens": len(known_words),
        "clean_tokens": len(clean_words),
        "model": {"model_name": model_name, "classes": classes},
        "latency_ms": latency_ms,
    }


# ---------------------------------------------------------------------------
# Utilitas baca artefak
# ---------------------------------------------------------------------------
def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _coerce_cell(value: str):
    if value is None:
        return ""
    s = value.strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return ""
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            return s
    if re.fullmatch(r"-?\d+\.\d+(?:[eE][+-]?\d+)?", s) or re.fullmatch(r"-?\d+[eE][+-]?\d+", s):
        try:
            return float(s)
        except ValueError:
            return s
    return s


def _read_csv_rows(filename: str) -> list[dict]:
    path = METRICS_DIR / filename
    if not path.exists():
        return []
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            return [
                {k: _coerce_cell(v) for k, v in row.items() if k is not None}
                for row in reader
                if any((v or "").strip() for v in row.values())
            ]
    except Exception:
        return []


def _health_payload() -> dict:
    manifest = _read_json(MANIFEST_PATH) or {}
    clf = None
    if pipeline is not None:
        try:
            clf = pipeline.named_steps.get("clf")
        except Exception:
            clf = None
    model_type = type(clf).__name__ if clf is not None else None
    model_path_rel = None
    if MODEL_PATH is not None and MODEL_PATH.exists():
        try:
            model_path_rel = MODEL_PATH.relative_to(BASE_DIR).as_posix()
        except ValueError:
            model_path_rel = MODEL_PATH.name
    return {
        "status": "ok" if pipeline is not None else "degraded",
        "model_loaded": pipeline is not None,
        "model_name": model_name,
        "model_path": model_path_rel,
        "model_type": model_type,
        "classes": CLASSES,
        "bias": model_bias,
        "threshold": CONFIDENCE_THRESHOLD,
        "vocab_size": len(MODEL_VOCAB),
        "config_loaded": bool(CONFIG_PATH.exists() and CONFIG),
        "pipeline": "translate_en -> preprocessing -> marker zx_* -> TF-IDF -> clf + bias OOF -> guard -> threshold",
        "test_metrics": manifest.get("test_metrics"),
        "dataset": manifest.get("dataset"),
        "verification": manifest.get("verification"),
        "frozen_at": manifest.get("frozen_at"),
    }


# ---------------------------------------------------------------------------
# Request/Response schema
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    text: str = Field(default="", max_length=2000)


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(default_factory=list, max_length=MAX_BATCH_SIZE)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[dict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return _health_payload()


@app.post("/api/predict")
def predict(req: PredictRequest):
    return _predict_record(req.text)


@app.post("/api/predict/batch")
def predict_batch(req: BatchPredictRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="Daftar teks batch kosong.")
    results = [_predict_record(t) for t in req.texts]
    return {
        "count": len(results),
        "model_name": model_name,
        "threshold": CONFIDENCE_THRESHOLD,
        "results": results,
    }


def _format_prediction_reply(res: dict) -> str:
    if res["status"] == "abstain":
        return (
            f"<b>Tidak diketahui</b> — {html.escape(str(res['reason'] or 'di luar domain'))} "
            f"(guard anti-halusinasi, confidence {res['confidence_pct']}%)."
        )
    label = res["predicted_sentiment"].capitalize()
    if res["status"] == "needs_review":
        return (
            f"<b>Ragu — perlu review</b>: prediksi {label} setelah bias OOF, tetapi keyakinan "
            f"{res['confidence_pct']}% &lt; threshold {int(res['threshold'] * 100)}%."
        )
    return (
        f"Hasil: <b>{label}</b> (keyakinan {res['confidence_pct']}%). "
        f"Aspek (heuristik): {html.escape(', '.join(res.get('aspects') or []))}."
    )


def _indobert_chat_line() -> str:
    rows = _read_csv_rows("indobert_metrics.csv")
    row = next((r for r in rows if str(r.get("Model")) == "IndoBERT_Finetuned"), None)
    if not row:
        return ""
    return (
        " Pembanding IndoBERT Lite fine-tuned (Notebook 05): "
        f"Accuracy {float(row.get('Accuracy', 0)) * 100:.2f}%, Macro-F1 {float(row.get('F1_Macro', 0)):.4f}, "
        f"Netral-F1 {float(row.get('Netral_F1', 0)):.4f}."
    )


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    msg = req.message.strip()
    lower = msg.lower()
    history = req.history or []

    if lower.startswith("uji:") or lower.startswith("uji :") or lower.startswith("prediksi:"):
        sample = re.sub(r"^(?:uji|prediksi)\s*:\s*", "", msg, flags=re.I).strip()
        if not sample:
            sample = "Top up saldo cepat tapi gagal bayar QRIS"
        res = _predict_record(sample)
        return {"reply": _format_prediction_reply(res), "prediction": res}

    if any(k in lower for k in ["ringkas", "sesi", "rekap"]):
        total = len(history)
        if not total:
            return {"reply": "Belum ada ulasan yang diuji di sesi ini."}
        pos = sum(1 for h in history if h.get("predicted_sentiment") == "positif" and h.get("status") != "abstain")
        neu = sum(1 for h in history if h.get("predicted_sentiment") == "netral" and h.get("status") != "abstain")
        neg = sum(1 for h in history if h.get("predicted_sentiment") == "negatif" and h.get("status") != "abstain")
        ragu = sum(1 for h in history if h.get("status") == "needs_review")
        abstain = sum(1 for h in history if h.get("status") == "abstain")
        return {
            "reply": (
                f"Dari <b>{total}</b> ulasan: Positif <b>{pos}</b>, Netral <b>{neu}</b>, "
                f"Negatif <b>{neg}</b>; ragu/perlu review <b>{ragu}</b>, tidak diketahui <b>{abstain}</b>."
            )
        }

    health_info = _health_payload()
    if any(k in lower for k in ["threshold", "keyakinan", "confidence", "ragu", "perlu review"]):
        thr = int(CONFIDENCE_THRESHOLD * 100)
        return {
            "reply": (
                f"Threshold confidence dipilih di validasi (Notebook 08): <b>{CONFIDENCE_THRESHOLD:.2f}</b> "
                f"(coverage ≥ {int(COVERAGE_TARGET * 100)}%, akurasi covered tertinggi). Prediksi dengan "
                f"probabilitas maksimum &lt; {thr}% ditandai <b>ragu_perlu_review</b>, tidak dipaksa berlabel. "
                f"Input tanpa kata bermakna/kosakata dikenal ditandai <b>tidak_diketahui</b> (guard anti-halusinasi)."
            )
        }

    if any(k in lower for k in ["abstain", "tidak diketahui", "guard", "ood", "di luar domain"]):
        v = health_info.get("verification") or {}
        rows = v.get("abstain_guard_rows")
        rate = v.get("abstain_guard_rate")
        extra = f" Pada test set: {rows} baris ({rate * 100:.2f}%) abstain." if rows is not None and rate is not None else ""
        return {
            "reply": (
                "Guard anti-halusinasi (Notebook 06/09): jika tidak ada kata bermakna atau tidak ada kosakata "
                "yang dikenali model TF-IDF, sistem mengembalikan <b>tidak_diketahui</b> alih-alih memaksa label."
                + extra
            )
        }

    if any(k in lower for k in ["pipeline", "preprocessing", "cara", "alur", "leksikon", "zx_"]):
        return {
            "reply": (
                "Pipeline final (Notebook 03/04/09): <b>translate_en</b> (EN→ID) → <b>normalisasi reduplikasi</b> "
                "(tiba-tiba→tiba tiba, jelek jelek→jelek) → <b>clean_text</b> → <b>normalize_text</b> (slang) → "
                "<b>remove_stopwords</b> (Sastrawi, kata negasi/kontras diproteksi) → <b>light_stemming</b> → "
                "marker leksikon <b>zx_*</b> (pos/neg/neu, dominan, negasi, kontras, tanya) → TF-IDF → "
                f"<b>{html.escape(str(model_name))}</b> → <b>bias OOF</b> {html.escape(json.dumps(model_bias, ensure_ascii=False))}. "
                "Negasi pada kata negatif dianggap netral (tidak jelek → netral)."
            )
        }

    if any(k in lower for k in ["model", "metrik", "akurasi", "f1", "evaluasi", "info"]):
        tm = health_info.get("test_metrics") or {}
        acc = tm.get("Accuracy")
        f1 = tm.get("F1_Macro")
        nf1 = tm.get("Netral_F1")
        metrics_line = (
            f" Test set: Accuracy <b>{acc * 100:.2f}%</b>, Macro-F1 <b>{f1:.4f}</b>, "
            f"Netral-F1 <b>{nf1:.4f}</b>."
            if None not in (acc, f1, nf1)
            else ""
        )
        ds = health_info.get("dataset") or {}
        data_line = (
            f" Dataset final: train {ds.get('train_rows', 0):,} / test {ds.get('test_rows', 0):,} ulasan."
            if ds
            else ""
        )
        return {
            "reply": (
                f"Model final aktif: <b>{html.escape(str(health_info.get('model_name')))}</b> "
                f"({html.escape(str(health_info.get('model_type')))} + TF-IDF Word + fitur leksikon + bias OOF)."
                + metrics_line
                + data_line
                + f" Threshold confidence: {CONFIDENCE_THRESHOLD:.2f}." + _indobert_chat_line()
            )
        }

    return {
        "reply": (
            "Coba: <b>Ringkas sesi</b>, <b>Info model</b>, <b>Threshold</b>, <b>Pipeline</b>, "
            "<b>Export md</b>, <b>PDF batch</b>, atau <b>Uji: [ulasan]</b>."
        )
    }


@app.get("/api/metrics")
def get_metrics():
    tables = {key: _read_csv_rows(filename) for key, filename in TABLE_FILES.items()}
    return {
        "model": _health_payload(),
        "manifest": _read_json(MANIFEST_PATH),
        "classic_report": _read_json(METRICS_DIR / "classic_classification_report.json"),
        "indobert_report": _read_json(METRICS_DIR / "indobert_classification_report.json"),
        "tables": tables,
        "threshold_info": {
            "selected": CONFIDENCE_THRESHOLD,
            "coverage_target": COVERAGE_TARGET,
            "note": "Dipilih pada validasi 10% train: coverage >= 90%, accuracy_covered tertinggi (Notebook 08).",
        },
    }


def _figure_items():
    evaluation, eda = [], []
    if not FIGURES_DIR.exists():
        return {"evaluation": evaluation, "eda": eda}
    all_rel = {p.relative_to(FIGURES_DIR).as_posix() for p in FIGURES_DIR.rglob("*.png")}

    def build(rel: str) -> dict:
        title, notebook = FIGURE_META.get(rel, (rel, ""))
        return {
            "name": rel,
            "file": Path(rel).name,
            "title": title,
            "notebook": notebook,
            "url": f"/api/figures/{rel}",
        }

    for rel in FIGURES_ORDER:
        if rel in all_rel:
            evaluation.append(build(rel))
    for rel in sorted(all_rel):
        if rel not in FIGURES_ORDER and not rel.startswith("eda/"):
            evaluation.append(build(rel))
    for rel in FIGURES_EDA_ORDER:
        if rel in all_rel:
            eda.append(build(rel))
    for rel in sorted(all_rel):
        if rel not in FIGURES_EDA_ORDER and rel.startswith("eda/"):
            eda.append(build(rel))
    return {"evaluation": evaluation, "eda": eda}


@app.get("/api/figures-list")
def get_figures_list():
    return _figure_items()


@app.get("/api/figures/{figure_path:path}")
def get_figure(figure_path: str):
    base = FIGURES_DIR.resolve()
    candidate = (FIGURES_DIR / figure_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        raise HTTPException(status_code=404, detail="Gambar tidak ditemukan.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Gambar tidak ditemukan.")
    return FileResponse(candidate, media_type="image/png")


@lru_cache(maxsize=1)
def _eda_summary_cached() -> dict:
    if not RAW_DATA_PATH.exists():
        return {}
    complaint_kw = re.compile(
        r"\b(?:tidak|ga|gak|gk|gagal|error|eror|kecewa|hilang|terpotong|lemot|lambat|susah|ribet|bug|crash|blokir)\b",
        re.I,
    )
    with open(RAW_DATA_PATH, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = list(reader)
    rating_counts = Counter()
    sentiment_by_rating = {"negatif": 0, "netral": 0, "positif": 0}
    lengths_chars, lengths_words = [], []
    tokens = Counter()
    missing = Counter()
    high_total = high_complaint = 0
    empty_content = 0
    app_version_missing = 0
    monthly_counts = Counter()
    complaint_by_rating = Counter()
    keywords = Counter()
    kw_re = re.compile(
        r"\b(?:top\s*up|topup|saldo|transfer|qris|bayar|pembayaran|dana cicil|cicil|"
        r"login|otp|pin|verifikasi|lemot|lambat|error|eror|gagal|force close|crash|bug|"
        r"cs|customer service|admin|promo|cashback|voucher|biaya|refund|tarik|akun|diblokir|blokir)\b",
        re.I,
    )
    keyword_display = {
        "topup": "top up", "top up": "top up", "customer service": "customer service",
    }
    for r in rows:
        content = r.get("content") or ""
        text = str(content)
        for c in columns:
            raw_val = r.get(c)
            if raw_val is None or str(raw_val).strip() == "":
                missing[c] += 1
        if not text.strip():
            empty_content += 1
        if not (r.get("app_version") or "").strip():
            app_version_missing += 1
        at = (r.get("at") or "").strip()
        month = at[:7] if len(at) >= 7 and at[4:5] == "-" else None
        if month:
            monthly_counts[month] += 1
        for kw in kw_re.findall(text):
            kw_norm = re.sub(r"\s+", " ", kw.lower())
            kw_norm = keyword_display.get(kw_norm, kw_norm)
            keywords[kw_norm] += 1
        lengths_chars.append(len(text))
        lengths_words.append(len(text.split()))
        tokens.update(re.findall(r"[a-z]+", text.lower()))
        try:
            score = int(float(r.get("score")))
        except (TypeError, ValueError):
            score = None
        if score in (1, 2, 3, 4, 5):
            rating_counts[score] += 1
            if score in (1, 2):
                sentiment_by_rating["negatif"] += 1
            elif score == 3:
                sentiment_by_rating["netral"] += 1
            else:
                sentiment_by_rating["positif"] += 1
            if complaint_kw.search(text):
                complaint_by_rating[score] += 1
            if score >= 4:
                high_total += 1
                if complaint_kw.search(text):
                    high_complaint += 1

    def stats(values):
        if not values:
            return {"count": 0, "mean": 0, "std": 0, "min": 0, "q25": 0, "median": 0, "q75": 0, "max": 0}
        arr = np.asarray(values, dtype=float)
        q = np.percentile(arr, [25, 50, 75])
        return {
            "count": len(values),
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std(ddof=1)), 2) if len(values) > 1 else 0.0,
            "min": int(arr.min()),
            "q25": round(float(q[0]), 2),
            "median": round(float(q[1]), 2),
            "q75": round(float(q[2]), 2),
            "max": int(arr.max()),
        }

    return {
        "rows": len(rows),
        "columns": columns,
        "rating_counts": {str(k): int(rating_counts.get(k, 0)) for k in range(1, 6)},
        "sentiment_by_rating": sentiment_by_rating,
        "char_length": stats(lengths_chars),
        "word_length": stats(lengths_words),
        "high_rating_complaint": {
            "count": high_complaint,
            "total": high_total,
            "pct": round(high_complaint / high_total * 100, 2) if high_total else 0.0,
        },
        "app_version_missing": {
            "count": app_version_missing,
            "pct": round(app_version_missing / len(rows) * 100, 2) if rows else 0.0,
        },
        "missing": {c: int(missing.get(c, 0)) for c in columns},
        "empty_content": empty_content,
        "top_words": [{"kata": w, "frekuensi": n} for w, n in tokens.most_common(20)],
        "monthly_counts": [
            {"bulan": m, "jumlah": int(monthly_counts[m])} for m in sorted(monthly_counts)
        ],
        "complaint_by_rating": [
            {
                "rating": r,
                "total": int(rating_counts.get(r, 0)),
                "keluhan": int(complaint_by_rating.get(r, 0)),
                "pct": round(complaint_by_rating.get(r, 0) / rating_counts[r] * 100, 2) if rating_counts.get(r) else 0.0,
            }
            for r in range(1, 6)
        ],
        "top_keywords": [{"kata": w, "frekuensi": n} for w, n in keywords.most_common(12)],
    }


@app.get("/api/eda-summary")
def get_eda_summary():
    return _eda_summary_cached()


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = PUBLIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path, media_type="text/html")
    raise HTTPException(status_code=404, detail="public/index.html tidak ditemukan.")
