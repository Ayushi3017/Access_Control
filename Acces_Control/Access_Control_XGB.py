import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, roc_auc_score,
    roc_curve, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier
import joblib


# ─────────────────────────────────────────────
# 1.  SYNTHETIC DATA GENERATION (cleaner, 20k)
# ─────────────────────────────────────────────

def generate_dataset(n_samples: int = 20000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    ip_classes   = rng.choice(["A", "B", "C", "D"], n_samples, p=[0.30, 0.30, 0.30, 0.10])
    dst_ports    = rng.integers(1, 65535, n_samples)
    user_roles   = rng.choice(
        ["admin", "engineer", "analyst", "guest"],
        n_samples, p=[0.10, 0.30, 0.35, 0.25]
    )
    hour_of_day  = rng.integers(0, 24, n_samples)
    failed_att   = rng.integers(0, 10, n_samples)
    vpn          = rng.choice([0, 1], n_samples, p=[0.35, 0.65])
    known_device = rng.choice([0, 1], n_samples, p=[0.25, 0.75])
    bytes_sent   = rng.exponential(scale=2000, size=n_samples).astype(int)
    session_dur  = rng.exponential(scale=300, size=n_samples).astype(int)   # NEW
    prev_grants  = rng.integers(0, 20, n_samples)                            # NEW: history

    def port_cat(p):
        if p < 1024:   return "well-known"
        if p < 49152:  return "registered"
        return "dynamic"

    port_cats    = np.array([port_cat(p) for p in dst_ports])
    is_biz       = ((hour_of_day >= 8) & (hour_of_day <= 18)).astype(int)

    # ── Cleaner label generation (less noise than v1) ──────────
    score = np.zeros(n_samples)

    # Role weight
    role_scores = {"admin": 0.45, "engineer": 0.35, "analyst": 0.22, "guest": 0.05}
    for role, val in role_scores.items():
        score += np.where(user_roles == role, val, 0.0)

    score += np.where(vpn == 1,            0.22, -0.12)
    score += np.where(known_device == 1,   0.18, -0.18)
    score += np.where(is_biz == 1,         0.10, -0.05)
    score -= failed_att * 0.07
    score += np.where(port_cats == "well-known",  0.05, 0.0)
    score += np.where(ip_classes == "D",          -0.22, 0.0)
    score += (prev_grants / 20) * 0.10             # trust history bonus

    # REDUCED noise vs v1 (0.08 vs 0.12)
    score += rng.normal(0, 0.08, n_samples)
    access_granted = (score > 0.35).astype(int)

    return pd.DataFrame({
        "src_ip_class":      ip_classes,
        "dst_port":          dst_ports,
        "port_category":     port_cats,
        "user_role":         user_roles,
        "hour_of_day":       hour_of_day,
        "is_business_hours": is_biz,
        "failed_attempts":   failed_att,
        "vpn_connected":     vpn,
        "known_device":      known_device,
        "bytes_sent":        bytes_sent,
        "session_duration":  session_dur,
        "prev_grants":       prev_grants,
        "access_granted":    access_granted,
    })


# ─────────────────────────────────────────────
# 2.  FEATURE ENGINEERING (richer than v1)
# ─────────────────────────────────────────────

# High-risk ports (databases, remote access, unsecured protocols)
HIGH_RISK_PORTS = {21, 22, 23, 25, 3306, 5432, 27017, 6379, 9200, 3389, 5900, 1433}
MED_RISK_PORTS  = {80, 8080, 8443, 8888, 9090}

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── Port risk tier (0=safe, 1=medium, 2=high) ──────────────
    df["port_risk"] = 0
    df.loc[df["dst_port"].isin(MED_RISK_PORTS),  "port_risk"] = 1
    df.loc[df["dst_port"].isin(HIGH_RISK_PORTS), "port_risk"] = 2

    # ── Composite trust score (0–4) ────────────────────────────
    df["trust_score"] = (
        df["vpn_connected"] +
        df["known_device"] +
        df["is_business_hours"] +
        (df["failed_attempts"] == 0).astype(int)
    )

    # ── Risk combos ────────────────────────────────────────────
    df["offhours_no_vpn"]      = ((df["is_business_hours"] == 0) & (df["vpn_connected"] == 0)).astype(int)
    df["high_fail_unknown"]    = ((df["failed_attempts"] >= 5) & (df["known_device"] == 0)).astype(int)
    df["risky_port_no_vpn"]    = ((df["port_risk"] == 2) & (df["vpn_connected"] == 0)).astype(int)
    df["guest_sensitive_port"] = ((df["user_role"] == "guest") & (df["port_risk"] == 2)).astype(int) \
                                  if "user_role" in df.columns else 0

    # ── Behavioural features ───────────────────────────────────
    df["log_bytes"]     = np.log1p(df["bytes_sent"])
    df["log_session"]   = np.log1p(df["session_duration"])
    df["fail_rate"]     = df["failed_attempts"] / (df["prev_grants"] + 1)  # ratio

    # ── Time of day buckets ────────────────────────────────────
    # 0=night(0-6), 1=morning(7-9), 2=work(10-17), 3=evening(18-23)
    df["time_bucket"] = pd.cut(
        df["hour_of_day"],
        bins=[-1, 6, 9, 17, 23],
        labels=[0, 1, 2, 3]
    ).astype(int)

    return df


# ─────────────────────────────────────────────
# 3.  PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    df = engineer_features(df)

    cat_cols = ["src_ip_class", "port_category", "user_role"]
    le = {}
    for col in cat_cols:
        enc = LabelEncoder()
        df[col] = enc.fit_transform(df[col])
        le[col] = enc

    feature_cols = [c for c in df.columns if c != "access_granted"]
    X = df[feature_cols]
    y = df["access_granted"]
    return X, y, le, feature_cols


# ─────────────────────────────────────────────
# 4.  OPTUNA HYPERPARAMETER TUNING
# ─────────────────────────────────────────────

def tune_model(X_train, y_train, n_trials: int = 50) -> dict:
    print(f"  🔍 Running Optuna ({n_trials} trials) — this takes ~1-2 min...")

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 200, 600),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
            "gamma":             trial.suggest_float("gamma", 0, 0.5),
            "reg_alpha":         trial.suggest_float("reg_alpha", 0, 1.0),
            "reg_lambda":        trial.suggest_float("reg_lambda", 0.5, 2.0),
            "scale_pos_weight":  (y_train == 0).sum() / (y_train == 1).sum(),
            "use_label_encoder": False,
            "eval_metric":       "logloss",
            "random_state":      42,
            "n_jobs":            -1,
        }
        model = XGBClassifier(**params)
        cv    = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        score = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    print(f"  ✅ Best CV AUC from tuning: {study.best_value:.4f}")
    return study.best_params


# ─────────────────────────────────────────────
# 5.  TRAIN WITH BEST PARAMS
# ─────────────────────────────────────────────

def train_model(X_train, y_train, best_params: dict) -> XGBClassifier:
    params = {
        **best_params,
        "scale_pos_weight":  (y_train == 0).sum() / (y_train == 1).sum(),
        "use_label_encoder": False,
        "eval_metric":       "logloss",
        "random_state":      42,
        "n_jobs":            -1,
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train, verbose=False)
    return model


# ─────────────────────────────────────────────
# 6.  EVALUATE
# ─────────────────────────────────────────────

def evaluate(model, X_test, y_test, feature_cols):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)

    print("=" * 55)
    print("           CLASSIFICATION REPORT")
    print("=" * 55)
    print(classification_report(y_test, y_pred, target_names=["DENIED", "GRANTED"]))
    print(f"  ROC-AUC Score : {auc:.4f}")
    print("=" * 55)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Access Control XGBoost v2 — Evaluation", fontsize=14, fontweight="bold")

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["DENIED", "GRANTED"],
        cmap="Blues", ax=axes[0]
    )
    axes[0].set_title("Confusion Matrix")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve")
    axes[1].legend()

    importances = pd.Series(
        model.feature_importances_, index=feature_cols
    ).sort_values(ascending=True)
    importances.plot(kind="barh", ax=axes[2], color="steelblue")
    axes[2].set_title("Feature Importances")
    axes[2].set_xlabel("Importance Score")

    plt.tight_layout()
    plt.savefig("evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  ✅ Evaluation chart saved → evaluation.png")


# ─────────────────────────────────────────────
# 7.  PREDICT NEW REQUESTS
# ─────────────────────────────────────────────

def predict_access(model, le: dict, feature_cols: list, requests: list) -> pd.DataFrame:
    df = pd.DataFrame(requests)
    df["is_business_hours"] = ((df["hour_of_day"] >= 8) & (df["hour_of_day"] <= 18)).astype(int)

    # defaults for new columns if not provided
    if "session_duration" not in df.columns:
        df["session_duration"] = 300
    if "prev_grants" not in df.columns:
        df["prev_grants"] = 5

    df = engineer_features(df)

    for col in ["src_ip_class", "port_category", "user_role"]:
        df[col] = le[col].transform(df[col])

    preds  = model.predict(df[feature_cols])
    probas = model.predict_proba(df[feature_cols])[:, 1]

    return pd.DataFrame({
        "user_role":     [r["user_role"]     for r in requests],
        "dst_port":      [r["dst_port"]      for r in requests],
        "vpn_connected": [r["vpn_connected"] for r in requests],
        "confidence_%":  (probas * 100).round(1),
        "decision":      ["✅ GRANTED" if p == 1 else "🚫 DENIED" for p in preds],
    })


# ─────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🔐 Access Control XGBoost Pipeline v2\n")

    # Data
    print("📊 Generating dataset (20,000 samples)...")
    df = generate_dataset(n_samples=20000)
    print(f"   Samples : {len(df):,}  |  "
          f"Granted: {df.access_granted.mean()*100:.1f}%  |  "
          f"Denied: {(1-df.access_granted.mean())*100:.1f}%\n")

    X, y, le, feature_cols = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"  Features used ({len(feature_cols)}): {', '.join(feature_cols)}\n")

    # Tune
    best_params = tune_model(X_train, y_train, n_trials=50)

    # Train
    print("\n🏋️  Training final model with best params...")
    model = train_model(X_train, y_train, best_params)

    # Cross-validate final model
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  5-Fold CV ROC-AUC : {scores.mean():.4f} ± {scores.std():.4f}")

    # Evaluate
    print()
    evaluate(model, X_test, y_test, feature_cols)

    # Save
    joblib.dump(
        {"model": model, "label_encoders": le, "features": feature_cols},
        "access_control_model.pkl"
    )
    print("  ✅ Model saved → access_control_model.pkl\n")

    # Demo
    print("🔍 Demo Predictions:\n")
    demo = [
        {"src_ip_class": "A", "dst_port": 443,  "port_category": "well-known",
         "user_role": "admin",    "hour_of_day": 10, "failed_attempts": 0,
         "vpn_connected": 1, "known_device": 1, "bytes_sent": 1500},

        {"src_ip_class": "D", "dst_port": 3306, "port_category": "well-known",
         "user_role": "guest",    "hour_of_day": 2,  "failed_attempts": 8,
         "vpn_connected": 0, "known_device": 0, "bytes_sent": 50000},

        {"src_ip_class": "C", "dst_port": 8080, "port_category": "registered",
         "user_role": "engineer", "hour_of_day": 19, "failed_attempts": 2,
         "vpn_connected": 1, "known_device": 1, "bytes_sent": 3000},

        {"src_ip_class": "B", "dst_port": 5432, "port_category": "well-known",
         "user_role": "analyst",  "hour_of_day": 23, "failed_attempts": 4,
         "vpn_connected": 0, "known_device": 0, "bytes_sent": 800},

        {"src_ip_class": "B", "dst_port": 443,  "port_category": "well-known",
         "user_role": "analyst",  "hour_of_day": 11, "failed_attempts": 0,
         "vpn_connected": 1, "known_device": 1, "bytes_sent": 2000},
    ]
    print(predict_access(model, le, feature_cols, demo).to_string(index=False))
    print()
