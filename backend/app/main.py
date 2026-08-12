
import os, json, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
from scipy.stats import ks_2samp

from .model import predict
from .rag import retrieve, generate_answer, ingest_directory

app = FastAPI(title="MLOps Churn + Local RAG Platform", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)
app.mount("/metrics", make_asgi_app())

LOG_FILE = Path(os.getenv("LOG_FILE", "/app/logs/predictions.log"))
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

REQUESTS = Counter("prediction_requests_total", "Prediction requests")
ERRORS = Counter("prediction_errors_total", "Prediction errors")
LATENCY = Histogram("prediction_latency_seconds", "Prediction latency")
CHURN_PROB = Histogram("churn_probability", "Churn probability", buckets=[.1,.2,.3,.4,.5,.6,.7,.8,.9,1])
DRIFT = Gauge("feature_ks_drift", "KS drift score", ["feature"])
RAG_REQUESTS = Counter("rag_requests_total", "RAG requests")
RAG_LATENCY = Histogram("rag_latency_seconds", "RAG latency")
RAG_RETRIEVAL_SCORE = Gauge("rag_latest_retrieval_score", "Latest top retrieval score")

TRAINING_BASELINE = {
    "tenure": np.linspace(1,72,500),
    "MonthlyCharges": np.linspace(20,120,500),
    "TotalCharges": np.linspace(20,5000,500)
}

class PredictionRequest(BaseModel):
    data: dict

class RagRequest(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=5, ge=1, le=10)

def drift_score(feature, value):
    baseline = TRAINING_BASELINE.get(feature)
    if baseline is None:
        return 0.0
    # Small rolling sample proxy for a demo; production systems should compare windows.
    sample = np.concatenate([baseline[:499], [float(value)]])
    return float(ks_2samp(baseline, sample).statistic)

def log_json(record):
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

@app.get("/health")
def health():
    return {"status": "ok", "model": "churn-logistic-regression", "timestamp": datetime.now(timezone.utc).isoformat()}

@app.post("/predict")
def predict_churn(req: PredictionRequest):
    start = time.perf_counter()
    request_id = str(uuid.uuid4())
    REQUESTS.inc()
    try:
        prediction, probability = predict(req.data)
        latency = time.perf_counter() - start
        LATENCY.observe(latency)
        CHURN_PROB.observe(probability)

        drift = {}
        for feature in ["tenure", "MonthlyCharges", "TotalCharges"]:
            score = drift_score(feature, req.data.get(feature, 0))
            drift[feature] = score
            DRIFT.labels(feature=feature).set(score)

        result = {
            "request_id": request_id,
            "prediction": prediction,
            "churn_probability": round(probability, 6),
            "confidence": round(max(probability, 1-probability), 6),
            "latency_ms": round(latency * 1000, 3),
            "model_version": "1.0.0",
            "drift_scores": drift,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        log_json({"type": "prediction", "input": req.data, **result})
        return result
    except Exception as e:
        ERRORS.inc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/predictions/recent")
def recent_predictions(limit: int = 50):
    if not LOG_FILE.exists():
        return []
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(x) for x in lines if x.strip()]

@app.get("/anomalies/recent")
def recent_anomalies(limit: int = 50):
    path = Path("/app/logs/anomalies.log")
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(x) for x in lines if x.strip()]

@app.get("/drift")
def drift():
    return {
        "features": [
            {"feature": f, "score": 0.0, "status": "normal"}
            for f in ["tenure","MonthlyCharges","TotalCharges"]
        ]
    }

@app.get("/monitoring/summary")
def monitoring_summary():
    return {
        "prediction_log_exists": LOG_FILE.exists(),
        "model_version": "1.0.0",
        "monitoring": "prometheus",
        "anomaly_detector": "IsolationForest"
    }

@app.post("/rag/ingest")
def rag_ingest():
    try:
        return {"chunks_indexed": ingest_directory()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/rag/upload")
async def rag_upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".pdf",".txt",".md")):
        raise HTTPException(status_code=400, detail="Only PDF/TXT/MD supported")
    destination = Path("/app/data/docs") / Path(file.filename).name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(await file.read())
    return {"filename": destination.name, "message": "Uploaded. Call /rag/ingest."}

@app.post("/rag/query")
async def rag_query(req: RagRequest):
    start = time.perf_counter()
    RAG_REQUESTS.inc()
    contexts = retrieve(req.query, req.top_k)
    if contexts:
        RAG_RETRIEVAL_SCORE.set(contexts[0]["score"])
    answer = await generate_answer(req.query, contexts)
    RAG_LATENCY.observe(time.perf_counter() - start)
    return {
        "answer": answer,
        "sources": contexts,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2)
    }
