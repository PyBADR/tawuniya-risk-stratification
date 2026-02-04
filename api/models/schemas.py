"""
Pydantic models for API requests and responses
Tawuniya Risk Stratification API
"""

from pydantic import BaseModel, Field, validator
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum


class RiskCategory(str, Enum):
    """Risk category classification"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"


class PatientFeatures(BaseModel):
    """Patient feature vector for prediction"""
    
    # Demographics
    age_numeric: float = Field(..., ge=0, le=120, description="Patient age in years")
    is_senior: int = Field(..., ge=0, le=1, description="Is 60+ years old (1=yes, 0=no)")
    is_child: int = Field(..., ge=0, le=1, description="Is under 18 (1=yes, 0=no)")
    gender_male: int = Field(..., ge=0, le=1, description="Gender (1=male, 0=female)")
    nationality_saudi: int = Field(..., ge=0, le=1, description="Nationality (1=Saudi, 0=non-Saudi)")
    enrollment_days: int = Field(..., ge=0, description="Days since enrollment")
    
    # Utilization metrics
    num_claims: int = Field(..., ge=0, description="Total claims count")
    total_cost: float = Field(..., ge=0, description="Total cost in SAR")
    avg_cost: float = Field(..., ge=0, description="Average cost per claim")
    std_cost: float = Field(0, ge=0, description="Standard deviation of costs")
    max_cost: float = Field(..., ge=0, description="Maximum single claim cost")
    claims_per_month: float = Field(..., ge=0, description="Monthly claim frequency")
    cost_volatility: float = Field(0, ge=0, description="Coefficient of variation")
    er_visits: int = Field(0, ge=0, description="Emergency room visit count")
    inpatient_stays: int = Field(0, ge=0, description="Hospital admission count")
    days_since_last_claim: int = Field(0, ge=0, description="Days since last claim")
    
    # Chronic conditions
    has_diabetes: int = Field(..., ge=0, le=1, description="Has diabetes diagnosis")
    has_hypertension: int = Field(..., ge=0, le=1, description="Has hypertension diagnosis")
    has_copd: int = Field(..., ge=0, le=1, description="Has COPD diagnosis")
    has_asthma: int = Field(..., ge=0, le=1, description="Has asthma diagnosis")
    has_heart_disease: int = Field(..., ge=0, le=1, description="Has heart disease diagnosis")
    has_ckd: int = Field(..., ge=0, le=1, description="Has chronic kidney disease")
    has_cancer: int = Field(..., ge=0, le=1, description="Has cancer diagnosis")
    has_stroke: int = Field(..., ge=0, le=1, description="Has stroke history")
    chronic_disease_count: int = Field(..., ge=0, le=10, description="Total chronic conditions")
    charlson_index: float = Field(..., ge=0, description="Charlson Comorbidity Index")
    
    # Medications
    num_unique_medications: int = Field(0, ge=0, description="Distinct medications")
    polypharmacy_flag: int = Field(0, ge=0, le=1, description=">=5 concurrent medications")
    medication_adherence_pdc: float = Field(0.8, ge=0, le=1, description="Proportion of Days Covered")
    total_rx_cost: float = Field(0, ge=0, description="Total pharmacy spend")
    avg_days_supply: float = Field(30, ge=0, description="Average days supply per fill")
    
    # Labs (optional)
    latest_hba1c: Optional[float] = Field(None, ge=0, le=20, description="Latest HbA1c value")
    abnormal_lab_count: int = Field(0, ge=0, description="Count of abnormal lab results")
    has_recent_labs: int = Field(0, ge=0, le=1, description="Has labs in last 90 days")
    avg_glucose: Optional[float] = Field(None, ge=0, description="Average glucose level")
    avg_bp_systolic: Optional[float] = Field(None, ge=0, description="Average systolic BP")
    avg_bp_diastolic: Optional[float] = Field(None, ge=0, description="Average diastolic BP")
    
    class Config:
        schema_extra = {
            "example": {
                "age_numeric": 55,
                "is_senior": 0,
                "is_child": 0,
                "gender_male": 1,
                "nationality_saudi": 1,
                "enrollment_days": 730,
                "num_claims": 12,
                "total_cost": 15000.50,
                "avg_cost": 1250.04,
                "std_cost": 500.0,
                "max_cost": 3500.0,
                "claims_per_month": 1.0,
                "cost_volatility": 0.4,
                "er_visits": 1,
                "inpatient_stays": 0,
                "days_since_last_claim": 30,
                "has_diabetes": 1,
                "has_hypertension": 1,
                "has_copd": 0,
                "has_asthma": 0,
                "has_heart_disease": 0,
                "has_ckd": 0,
                "has_cancer": 0,
                "has_stroke": 0,
                "chronic_disease_count": 2,
                "charlson_index": 2.0,
                "num_unique_medications": 3,
                "polypharmacy_flag": 0,
                "medication_adherence_pdc": 0.85,
                "total_rx_cost": 2500.0,
                "avg_days_supply": 30,
                "latest_hba1c": 7.2,
                "abnormal_lab_count": 2,
                "has_recent_labs": 1,
                "avg_glucose": 140.0,
                "avg_bp_systolic": 135.0,
                "avg_bp_diastolic": 85.0
            }
        }


class PredictionRequest(BaseModel):
    """Single prediction request"""
    patient_id: Optional[str] = Field(None, description="Optional patient identifier")
    features: PatientFeatures


class PredictionResponse(BaseModel):
    """Single prediction response"""
    request_id: str = Field(..., description="Unique request identifier")
    patient_id: Optional[str] = Field(None, description="Patient identifier if provided")
    risk_score: float = Field(..., ge=0, le=1, description="Probability of high risk (0-1)")
    risk_category: RiskCategory = Field(..., description="Risk category classification")
    percentile: float = Field(..., ge=0, le=100, description="Risk percentile (0-100)")
    timestamp: datetime = Field(..., description="Prediction timestamp")
    model_version: str = Field("1.0.0", description="Model version used")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    patients: List[PatientFeatures] = Field(..., max_items=1000, description="List of patient features")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    request_id: str = Field(..., description="Unique request identifier")
    predictions: List[Dict[str, Any]] = Field(..., description="List of predictions")
    count: int = Field(..., description="Number of predictions")
    timestamp: datetime = Field(..., description="Prediction timestamp")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class ExplanationResponse(BaseModel):
    """SHAP explanation response"""
    patient_id: str = Field(..., description="Patient identifier")
    risk_score: float = Field(..., ge=0, le=1, description="Predicted risk score")
    risk_category: RiskCategory = Field(..., description="Risk category")
    top_features: List[Dict[str, Any]] = Field(..., description="Top contributing features")
    base_value: float = Field(..., description="SHAP base value")
    timestamp: datetime = Field(..., description="Explanation timestamp")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(..., description="Check timestamp")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    feature_count: int = Field(..., description="Number of features expected")
    version: str = Field("1.0.0", description="API version")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")
