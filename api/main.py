"""
Tawuniya Risk Stratification API
FastAPI application for risk score prediction
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import uuid
import time
import logging
from pathlib import Path
from typing import Dict, List, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Create app
app = FastAPI(
    title="Tawuniya Risk Stratification API",
    description="Population Health Management - Risk Score Prediction",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
scaler = None
feature_names = None
start_time = None

# Feature order for prediction
FEATURE_ORDER = [
    'age_numeric', 'is_senior', 'is_child', 'gender_male', 'nationality_saudi', 'enrollment_days',
    'num_claims', 'total_cost', 'avg_cost', 'std_cost', 'max_cost', 'claims_per_month',
    'cost_volatility', 'er_visits', 'inpatient_stays', 'days_since_last_claim',
    'has_diabetes', 'has_hypertension', 'has_copd', 'has_asthma', 'has_heart_disease',
    'has_ckd', 'has_cancer', 'has_stroke', 'chronic_disease_count', 'charlson_index',
    'num_unique_medications', 'polypharmacy_flag', 'medication_adherence_pdc',
    'total_rx_cost', 'avg_days_supply', 'latest_hba1c', 'abnormal_lab_count',
    'has_recent_labs', 'avg_glucose', 'avg_bp_systolic', 'avg_bp_diastolic'
]

def categorize_risk(score: float) -> str:
    if score < 0.25: return "LOW"
    elif score < 0.50: return "MEDIUM"
    elif score < 0.75: return "HIGH"
    else: return "VERY_HIGH"

@app.on_event("startup")
async def startup_event():
    global model, scaler, feature_names, start_time
    start_time = time.time()
    logger.info("Starting Tawuniya Risk API...")
    
    try:
        models_dir = Path("models")
        model_files = list(models_dir.glob("xgboost_model_*.pkl"))
        if model_files:
            latest_model = sorted(model_files)[-1]
            model = joblib.load(latest_model)
            scaler_file = str(latest_model).replace("xgboost_model", "scaler")
            if Path(scaler_file).exists():
                scaler = joblib.load(scaler_file)
            feature_file = str(latest_model).replace("xgboost_model", "feature_names")
            if Path(feature_file).exists():
                feature_names = joblib.load(feature_file)
            logger.info(f"Model loaded: {latest_model}")
        else:
            logger.warning("No model found in models/ directory")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")

@app.get("/")
async def root():
    return {"service": "Tawuniya Risk Stratification API", "version": "1.0.0", "status": "operational"}

@app.get("/health")
async def health_check():
    uptime = time.time() - start_time if start_time else 0
    return {
        "status": "healthy" if model is not None else "degraded",
        "timestamp": datetime.utcnow().isoformat(),
        "model_loaded": model is not None,
        "feature_count": len(feature_names) if feature_names else 0,
        "version": "1.0.0",
        "uptime_seconds": round(uptime, 2)
    }

@app.post("/predict")
async def predict(features: Dict[str, Any]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    request_id = str(uuid.uuid4())
    try:
        # Build feature vector
        X = np.array([[features.get(f, 0) for f in FEATURE_ORDER]])
        if scaler:
            X = scaler.transform(X)
        risk_score = float(model.predict_proba(X)[0, 1])
        
        return {
            "request_id": request_id,
            "risk_score": round(risk_score, 4),
            "risk_category": categorize_risk(risk_score),
            "percentile": round(risk_score * 100, 1),
            "timestamp": datetime.utcnow().isoformat(),
            "model_version": "1.0.0"
        }
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict")
async def batch_predict(patients: List[Dict[str, Any]]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if len(patients) > 1000:
        raise HTTPException(status_code=400, detail="Batch size exceeds limit (max 1000)")
    
    request_id = str(uuid.uuid4())
    start = time.time()
    
    try:
        X = np.array([[p.get(f, 0) for f in FEATURE_ORDER] for p in patients])
        if scaler:
            X = scaler.transform(X)
        scores = model.predict_proba(X)[:, 1]
        
        predictions = [{"index": i, "risk_score": round(float(s), 4), "risk_category": categorize_risk(s)} for i, s in enumerate(scores)]
        
        return {
            "request_id": request_id,
            "predictions": predictions,
            "count": len(predictions),
            "timestamp": datetime.utcnow().isoformat(),
            "processing_time_ms": round((time.time() - start) * 1000, 2)
        }
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
