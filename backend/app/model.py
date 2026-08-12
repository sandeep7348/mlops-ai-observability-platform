
from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

MODEL_PATH = Path("/app/data/churn_model.joblib")

CATEGORICAL = [
    "gender","Partner","Dependents","PhoneService","MultipleLines",
    "InternetService","OnlineSecurity","OnlineBackup","DeviceProtection",
    "TechSupport","StreamingTV","StreamingMovies","Contract",
    "PaperlessBilling","PaymentMethod"
]
NUMERIC = ["SeniorCitizen","tenure","MonthlyCharges","TotalCharges"]

def _train_demo_model():
    rng = np.random.default_rng(42)
    n = 4000
    rows = []
    y = []

    internet = ["DSL","Fiber optic","No"]
    contracts = ["Month-to-month","One year","Two year"]
    payments = ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]

    for _ in range(n):
        tenure = int(rng.integers(1, 73))
        monthly = float(rng.uniform(20, 120))
        contract = rng.choice(contracts, p=[.55,.25,.20])
        senior = int(rng.random() < .18)
        fiber = rng.choice(internet, p=[.35,.5,.15])
        electronic = rng.random() < .35

        risk = (
            1.8
            - 0.045 * tenure
            + 0.018 * (monthly - 70)
            + 0.9 * (contract == "Month-to-month")
            + 0.55 * (fiber == "Fiber optic")
            + 0.45 * electronic
            + 0.35 * senior
            + rng.normal(0, .45)
        )
        prob = 1 / (1 + np.exp(-risk))
        churn = int(rng.random() < prob)

        row = {
            "gender": rng.choice(["Male","Female"]),
            "SeniorCitizen": senior,
            "Partner": rng.choice(["Yes","No"]),
            "Dependents": rng.choice(["Yes","No"]),
            "PhoneService": rng.choice(["Yes","No"], p=[.9,.1]),
            "MultipleLines": rng.choice(["Yes","No","No phone service"]),
            "InternetService": fiber,
            "OnlineSecurity": rng.choice(["Yes","No","No internet service"]),
            "OnlineBackup": rng.choice(["Yes","No","No internet service"]),
            "DeviceProtection": rng.choice(["Yes","No","No internet service"]),
            "TechSupport": rng.choice(["Yes","No","No internet service"]),
            "StreamingTV": rng.choice(["Yes","No","No internet service"]),
            "StreamingMovies": rng.choice(["Yes","No","No internet service"]),
            "Contract": contract,
            "PaperlessBilling": rng.choice(["Yes","No"]),
            "PaymentMethod": rng.choice(payments),
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": monthly * tenure + float(rng.normal(0, 50))
        }
        rows.append(row)
        y.append(churn)

    import pandas as pd
    df = pd.DataFrame(rows)
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC)
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=1000))
    ])
    pipe.fit(df[CATEGORICAL + NUMERIC], y)
    joblib.dump(pipe, MODEL_PATH)
    return pipe, df

def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return _train_demo_model()[0]

MODEL = load_model()

def predict(payload: dict):
    import pandas as pd
    row = pd.DataFrame([payload])
    p = float(MODEL.predict_proba(row)[0, 1])
    return int(p >= 0.5), p
