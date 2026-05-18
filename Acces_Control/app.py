from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import joblib
import os

# ── Load model on startup ─────────────────────────────────────
MODEL_PATH = "access_control_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' not found. "
        "Run Access_Control_XGB.py first to generate it."
    )

bundle       = joblib.load(MODEL_PATH)
model        = bundle["model"]
le           = bundle["label_encoders"]
feature_cols = bundle["features"]

# ── App setup ────────────────────────────────────────────────
app = FastAPI(
    title="Access Control API",
    description="Predicts whether network access should be GRANTED or DENIED using XGBoost.",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Constants (must match training script) ────────────────────
HIGH_RISK_PORTS = {21, 22, 23, 25, 3306, 5432, 27017, 6379, 9200, 3389, 5900, 1433}
MED_RISK_PORTS  = {80, 8080, 8443, 8888, 9090}


# ── Request / Response schemas ────────────────────────────────
class AccessRequest(BaseModel):
    src_ip_class:   str   = Field(...,  example="B",        description="IP class: A, B, C, or D")
    dst_port:       int   = Field(...,  example=443,         description="Destination port (1-65535)")
    port_category:  str   = Field(...,  example="well-known",description="well-known, registered, or dynamic")
    user_role:      str   = Field(...,  example="engineer",  description="admin, engineer, analyst, or guest")
    hour_of_day:    int   = Field(...,  example=10,          description="Hour (0-23)")
    failed_attempts:int   = Field(...,  example=0,           description="Recent failed login attempts (0-9)")
    vpn_connected:  int   = Field(...,  example=1,           description="VPN active: 1=yes, 0=no")
    known_device:   int   = Field(...,  example=1,           description="Known device: 1=yes, 0=no")
    bytes_sent:     int   = Field(...,  example=1500,        description="Average bytes sent in session")
    session_duration:int  = Field(300,  example=300,         description="Session duration in seconds")
    prev_grants:    int   = Field(5,    example=5,           description="Previous successful grants (0-19)")


class AccessResponse(BaseModel):
    decision:       str
    confidence_pct: float
    risk_level:     str
    message:        str


# ── Feature engineering (mirrors training script) ─────────────
def build_features(req: AccessRequest) -> pd.DataFrame:
    row = req.model_dump()
    row["is_business_hours"] = int(8 <= req.hour_of_day <= 18)
    df = pd.DataFrame([row])

    # Port risk tier
    df["port_risk"] = 0
    df.loc[df["dst_port"].isin(MED_RISK_PORTS),  "port_risk"] = 1
    df.loc[df["dst_port"].isin(HIGH_RISK_PORTS), "port_risk"] = 2

    # Trust score
    df["trust_score"] = (
        df["vpn_connected"] +
        df["known_device"] +
        df["is_business_hours"] +
        (df["failed_attempts"] == 0).astype(int)
    )

    # Risk combos
    df["offhours_no_vpn"]      = int((not row["is_business_hours"]) and (req.vpn_connected == 0))
    df["high_fail_unknown"]    = int(req.failed_attempts >= 5 and req.known_device == 0)
    df["risky_port_no_vpn"]    = int(df["port_risk"].iloc[0] == 2 and req.vpn_connected == 0)
    df["guest_sensitive_port"] = int(req.user_role == "guest" and df["port_risk"].iloc[0] == 2)

    # Behavioural
    df["log_bytes"]   = np.log1p(req.bytes_sent)
    df["log_session"] = np.log1p(req.session_duration)
    df["fail_rate"]   = req.failed_attempts / (req.prev_grants + 1)

    # Time bucket
    h = req.hour_of_day
    df["time_bucket"] = 0 if h <= 6 else (1 if h <= 9 else (2 if h <= 17 else 3))

    # Encode categoricals
    for col in ["src_ip_class", "port_category", "user_role"]:
        df[col] = le[col].transform(df[col])

    return df[feature_cols]


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service":     "Access Control API v2",
        "status":      "running",
        "model_auc":   "0.985",
        "accuracy":    "93%",
        "docs":        "/docs"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=AccessResponse)
def predict(req: AccessRequest):
    X        = build_features(req)
    pred     = int(model.predict(X)[0])
    prob     = float(model.predict_proba(X)[0][1])
    conf_pct = round(prob * 100, 1)

    # Risk level based on confidence
    if pred == 1:
        risk = "LOW" if conf_pct >= 80 else "MEDIUM"
    else:
        risk = "HIGH" if conf_pct <= 20 else "MEDIUM"

    return AccessResponse(
        decision       = "GRANTED" if pred == 1 else "DENIED",
        confidence_pct = conf_pct,
        risk_level     = risk,
        message        = (
            f"Access {'granted' if pred == 1 else 'denied'} "
            f"with {conf_pct}% confidence. Risk level: {risk}."
        )
    )


@app.post("/predict/batch")
def predict_batch(requests: list[AccessRequest]):
    results = []
    for req in requests:
        X        = build_features(req)
        pred     = int(model.predict(X)[0])
        prob     = float(model.predict_proba(X)[0][1])
        conf_pct = round(prob * 100, 1)
        results.append({
            "user_role":      req.user_role,
            "dst_port":       req.dst_port,
            "decision":       "GRANTED" if pred == 1 else "DENIED",
            "confidence_pct": conf_pct,
        })
    return {"results": results, "total": len(results)}
