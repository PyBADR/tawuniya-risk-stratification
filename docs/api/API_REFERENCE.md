# API Reference

## Tawuniya Risk Stratification API v1.0

---

## Base URL

```
http://localhost:8000
```

Production:
```
https://api.tawuniya.com/risk
```

---

## Authentication

Currently, the API does not require authentication for development. Production deployment should implement:

- API Key authentication
- OAuth 2.0 / JWT tokens
- Rate limiting per client

---

## Endpoints

### 1. Root

**GET /**

Returns API information and available endpoints.

**Response:**
```json
{
  "service": "Tawuniya Risk Stratification API",
  "version": "1.0.0",
  "status": "operational",
  "endpoints": {
    "health": "/health",
    "predict": "/predict",
    "batch": "/batch_predict",
    "explain": "/explain/{patient_id}",
    "docs": "/docs"
  }
}
```

---

### 2. Health Check

**GET /health**

Returns API health status and model information.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-02-04T09:30:00.000Z",
  "model_loaded": true,
  "feature_count": 37,
  "version": "1.0.0",
  "uptime_seconds": 3600.5
}
```

**Status Codes:**
- `200 OK`: Service is healthy
- `503 Service Unavailable`: Model not loaded or service degraded

---

### 3. Single Prediction

**POST /predict**

Predict risk score for a single patient.

**Request Headers:**
```
Content-Type: application/json
```

**Request Body:**
```json
{
  "features": {
    "age_numeric": 55,
    "is_senior": 0,
    "is_child": 0,
    "gender_male": 1,
    "nationality_saudi": 1,
    "num_claims": 12,
    "total_cost": 15000.50,
    "avg_cost": 1250.04,
    "std_cost": 500.0,
    "max_cost": 3500.0,
    "claims_per_month": 1.0,
    "cost_volatility": 0.4,
    "er_visits": 2,
    "inpatient_stays": 1,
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
    "latest_hba1c": 7.2,
    "avg_hba1c": 7.0,
    "latest_ldl": 120.0,
    "latest_hdl": 45.0,
    "latest_triglycerides": 180.0,
    "latest_creatinine": 1.1,
    "latest_egfr": 75.0,
    "abnormal_lab_count": 3,
    "lab_test_count": 15,
    "days_since_last_lab": 45
  }
}
```

**Response:**
```json
{
  "request_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "risk_score": 0.73,
  "risk_category": "HIGH",
  "percentile": 85.2,
  "timestamp": "2026-02-04T09:30:00.000Z"
}
```

**Risk Categories:**
| Score Range | Category | Recommended Action |
|-------------|----------|-------------------|
| 0.00 - 0.25 | LOW | Standard care |
| 0.25 - 0.50 | MEDIUM | Preventive outreach |
| 0.50 - 0.75 | HIGH | Care management enrollment |
| 0.75 - 1.00 | VERY_HIGH | Intensive case management |

**Status Codes:**
- `200 OK`: Prediction successful
- `400 Bad Request`: Invalid input features
- `422 Unprocessable Entity`: Validation error
- `500 Internal Server Error`: Model prediction failed

---

### 4. Batch Prediction

**POST /batch_predict**

Predict risk scores for multiple patients (max 1000).

**Request Body:**
```json
{
  "patients": [
    {
      "patient_id": "PT_00000001",
      "features": { ... }
    },
    {
      "patient_id": "PT_00000002",
      "features": { ... }
    }
  ]
}
```

**Response:**
```json
{
  "request_id": "batch-123456",
  "predictions": [
    {
      "patient_id": "PT_00000001",
      "risk_score": 0.73,
      "risk_category": "HIGH",
      "percentile": 85.2
    },
    {
      "patient_id": "PT_00000002",
      "risk_score": 0.25,
      "risk_category": "LOW",
      "percentile": 32.1
    }
  ],
  "count": 2,
  "timestamp": "2026-02-04T09:30:00.000Z"
}
```

**Status Codes:**
- `200 OK`: Batch prediction successful
- `400 Bad Request`: Batch size exceeds 1000 or invalid input
- `500 Internal Server Error`: Batch prediction failed

---

### 5. Explanation (SHAP)

**GET /explain/{patient_id}**

Get SHAP-based explanation for a patient's prediction.

**Path Parameters:**
- `patient_id` (string): Patient identifier

**Query Parameters:**
- `top_n` (int, optional): Number of top features to return (default: 10)

**Response:**
```json
{
  "patient_id": "PT_00000001",
  "risk_score": 0.73,
  "base_value": 0.10,
  "top_features": [
    {
      "feature": "total_cost",
      "value": 15000.50,
      "shap_value": 0.25,
      "direction": "increases_risk"
    },
    {
      "feature": "has_diabetes",
      "value": 1,
      "shap_value": 0.18,
      "direction": "increases_risk"
    },
    {
      "feature": "medication_adherence_pdc",
      "value": 0.85,
      "shap_value": -0.05,
      "direction": "decreases_risk"
    }
  ],
  "explanation_text": "This patient has HIGH risk primarily due to high total costs (15,000 SAR) and diabetes diagnosis. Good medication adherence (85%) partially mitigates risk."
}
```

---

### 6. OpenAPI Documentation

**GET /docs**

Interactive Swagger UI documentation.

**GET /redoc**

ReDoc-style API documentation.

**GET /openapi.json**

OpenAPI 3.0 specification in JSON format.

---

## Error Responses

All errors follow this format:

```json
{
  "detail": "Error message describing the issue",
  "error_code": "VALIDATION_ERROR",
  "timestamp": "2026-02-04T09:30:00.000Z"
}
```

**Common Error Codes:**

| Code | HTTP Status | Description |
|------|-------------|-------------|
| `VALIDATION_ERROR` | 400 | Invalid input data |
| `MISSING_FEATURE` | 400 | Required feature missing |
| `RATE_LIMIT_EXCEEDED` | 429 | Too many requests |
| `MODEL_ERROR` | 500 | Model prediction failed |
| `SERVICE_UNAVAILABLE` | 503 | Service temporarily unavailable |

---

## Rate Limiting

| Tier | Limit | Window |
|------|-------|--------|
| Default | 100 requests | 60 seconds |
| Premium | 1000 requests | 60 seconds |

Rate limit headers:
```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1707040260
```

---

## Feature Schema

### Required Features

All 37 features must be provided for prediction:

```typescript
interface PatientFeatures {
  // Demographics
  age_numeric: number;        // 0-120
  is_senior: 0 | 1;          // Age >= 60
  is_child: 0 | 1;           // Age <= 17
  gender_male: 0 | 1;
  nationality_saudi: 0 | 1;
  
  // Utilization
  num_claims: number;         // >= 0
  total_cost: number;         // >= 0 (SAR)
  avg_cost: number;           // >= 0
  std_cost: number;           // >= 0
  max_cost: number;           // >= 0
  claims_per_month: number;   // >= 0
  cost_volatility: number;    // >= 0
  er_visits: number;          // >= 0
  inpatient_stays: number;    // >= 0
  days_since_last_claim: number; // >= 0
  
  // Chronic Conditions
  has_diabetes: 0 | 1;
  has_hypertension: 0 | 1;
  has_copd: 0 | 1;
  has_asthma: 0 | 1;
  has_heart_disease: 0 | 1;
  has_ckd: 0 | 1;
  has_cancer: 0 | 1;
  has_stroke: 0 | 1;
  chronic_disease_count: number; // 0-8
  
  // Comorbidity
  charlson_index: number;     // >= 0
  
  // Medications
  num_unique_medications: number; // >= 0
  polypharmacy_flag: 0 | 1;   // >= 5 medications
  medication_adherence_pdc: number; // 0-1
  total_rx_cost: number;      // >= 0
  
  // Laboratory
  latest_hba1c: number;       // 0-20
  avg_hba1c: number;          // 0-20
  latest_ldl: number;         // >= 0
  latest_hdl: number;         // >= 0
  latest_triglycerides: number; // >= 0
  latest_creatinine: number;  // >= 0
  latest_egfr: number;        // >= 0
  abnormal_lab_count: number; // >= 0
  lab_test_count: number;     // >= 0
  days_since_last_lab: number; // >= 0
}
```

---

## Code Examples

### Python

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "features": {
            "age_numeric": 55,
            "has_diabetes": 1,
            # ... all 37 features
        }
    }
)

result = response.json()
print(f"Risk Score: {result['risk_score']}")
print(f"Category: {result['risk_category']}")
```

### cURL

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"age_numeric": 55, ...}}'
```

### PowerShell

```powershell
$body = @{
    features = @{
        age_numeric = 55
        has_diabetes = 1
        # ... all features
    }
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

---

## Changelog

### v1.0.0 (February 2026)
- Initial release
- Single and batch prediction endpoints
- SHAP explanations
- Rate limiting

---

## Support

- **Documentation**: https://docs.tawuniya.com/risk-api
- **Issues**: https://github.com/tawuniya/risk-stratification/issues
- **Email**: api-support@tawuniya.com
