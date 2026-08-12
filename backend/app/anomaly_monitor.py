
import os, json, time
from pathlib import Path
from prometheus_client import start_http_server, Counter, Gauge
from sklearn.ensemble import IsolationForest
import numpy as np

LOG_FILE = Path(os.getenv("LOG_FILE", "/app/logs/predictions.log"))
ANOMALY_FILE = Path(os.getenv("ANOMALY_LOG_FILE", "/app/logs/anomalies.log"))
ANOMALY_FILE.parent.mkdir(parents=True, exist_ok=True)

TOTAL = Counter("log_anomalies_total", "Detected log anomalies")
SCORE = Gauge("latest_anomaly_score", "Latest IsolationForest anomaly score")
ROWS = Counter("anomaly_rows_processed_total", "Rows processed by anomaly monitor")

model = IsolationForest(
    n_estimators=150,
    contamination=0.05,
    random_state=42
)

seen = 0
history = []

def read_new():
    global seen
    if not LOG_FILE.exists():
        return []
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()
    new = lines[seen:]
    seen = len(lines)
    return [json.loads(x) for x in new if x.strip()]

def process(rows):
    global history
    for r in rows:
        history.append([r.get("latency_ms", 0), r.get("churn_probability", 0)])
        ROWS.inc()

    if len(history) < 30:
        return

    X = np.asarray(history[-1000:], dtype=float)
    model.fit(X)

    for r in rows:
        x = np.asarray([[r.get("latency_ms", 0), r.get("churn_probability", 0)]])
        score = float(model.decision_function(x)[0])
        label = int(model.predict(x)[0])
        SCORE.set(score)

        if label == -1:
            TOTAL.inc()
            record = {
                "timestamp": r.get("timestamp"),
                "request_id": r.get("request_id"),
                "latency_ms": r.get("latency_ms"),
                "churn_probability": r.get("churn_probability"),
                "anomaly_score": score
            }
            with ANOMALY_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

if __name__ == "__main__":
    start_http_server(9200)
    while True:
        try:
            process(read_new())
        except Exception as e:
            print("monitor error:", e, flush=True)
        time.sleep(5)
