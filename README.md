
# MLOps Observability + Local RAG — Churn Prediction

Production-style ML serving combined with a fully local RAG pipeline.

## Stack

- FastAPI
- Scikit-learn churn model
- Structured JSON logging
- KS-test feature drift
- IsolationForest anomaly detection
- Prometheus
- Grafana
- Qdrant
- Sentence Transformers
- Ollama
- Docker Compose
- Nginx frontend

Qdrant is self-hosted through Docker and exposes its local REST service on port 6333. The Python client supports server mode and local mode; this project uses server mode so the vector store remains a separate service.

## Start

```bash
docker compose up --build
```

The first startup downloads the local embedding model and Ollama model, so it can take several minutes.

## URLs

- Frontend: http://localhost:8081
- API docs: http://localhost:8000/docs
- Prometheus: http://localhost:9091
- Grafana: http://localhost:3002
- Qdrant dashboard: http://localhost:6333/dashboard
- Ollama: http://localhost:11434

Grafana login: admin / admin

## RAG

Put PDF/TXT/MD files into:

```text
data/docs/
```

Then call:

```bash
curl -X POST http://localhost:8000/rag/ingest
```

Ask a question:

```bash
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What does this document say about churn?","top_k":5}'
```

## Churn API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"data":{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":65.5,"TotalCharges":786.0}}'
```

## Important production notes

1. The churn model is a deterministic demo model generated at first startup because no original training artifact was supplied. Replace `backend/app/model.py` with your real trained Telco churn model before publishing results.
2. The KS implementation is intentionally lightweight for the demo. In production, maintain rolling reference/current windows and compute drift over batches rather than comparing a single observation to a synthetic baseline.
3. Restrict CORS, authentication, and Grafana anonymous access before exposing the system beyond localhost.
4. Pin Docker image versions for reproducible production deployments.
5. For GPU Ollama, configure the Compose service according to the host's GPU runtime.
