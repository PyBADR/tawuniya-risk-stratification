# 🏥 Tawuniya Risk Stratification

**Machine Learning-Based Risk Stratification for Population Health Management**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## 📝 Overview

This project develops a machine learning model for risk stratification in population health management, specifically designed for the Saudi Arabian healthcare context. The system identifies high-risk patients who are likely to incur high healthcare costs in the future, enabling proactive care management.

### Key Features

- 🧠 **XGBoost-based Risk Model**: Achieves AUC ≥ 0.80 for identifying high-risk patients
- 📊 **25+ Engineered Features**: Demographics, utilization, chronic conditions, medications
- 🔍 **SHAP Explainability**: Transparent model explanations for clinical decision support
- ⚖️ **Fairness Auditing**: Ensures equitable predictions across demographic groups
- 🚀 **Production-Ready API**: FastAPI with rate limiting, logging, and health checks
- 🐳 **Containerized Deployment**: Docker Compose for easy setup

## 🏗️ Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   PostgreSQL    │     │    MongoDB      │     │     Ollama      │
│  (Structured)   │     │  (Audit Logs)  │     │   (LLM Gen)     │
└────────┬────────┘     └────────┬────────┘     └────────┬────────┘
        │                       │                       │
        └───────────┬───────────┴───────────┘
                    │
        ┌───────────┴───────────┐
        │     FastAPI Server     │
        │   (Risk Prediction)    │
        └────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.10+
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/tawuniya/risk-stratification.git
cd tawuniya-risk-stratification

# Run setup script
chmod +x setup.sh
./setup.sh

# Or manually:
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start Docker services
docker-compose up -d

# 4. Initialize database
psql -h localhost -U postgres -d tawuniya_risk -f init_scripts/01_create_schema.sql
```

### Verify Installation

```bash
# Check Docker containers
docker-compose ps

# Test API
curl http://localhost:8000/health
```

## 📁 Project Structure

```
tawuniya-risk-stratification/
├── api/                    # FastAPI application
│   ├── endpoints/          # API route handlers
│   ├── middleware/         # Rate limiting, logging
│   ├── models/             # Pydantic schemas
│   └── services/           # Business logic
├── configs/                # Configuration files
├── data/                   # Data directories
│   ├── raw/                # Raw data (gitignored)
│   ├── processed/          # Processed features
│   └── external/           # Reference data
├── docs/                   # Documentation
├── models/                 # Trained models (gitignored)
├── notebooks/              # Jupyter notebooks
├── outputs/                # Figures, reports, metrics
├── scripts/                # Utility scripts
├── src/                    # Source code
│   ├── data/               # Data generators & loaders
│   ├── features/           # Feature engineering
│   ├── models/             # ML models
│   └── utils/              # Utilities
├── tests/                  # Test suite
├── docker-compose.yml      # Docker services
├── requirements.txt        # Python dependencies
└── pyproject.toml          # Project configuration
```

## 📊 Usage

### Generate Synthetic Data

```bash
# Generate 100K patients
python -m src.data.generators.patient_generator --n-patients 100000

# Generate claims
python -m src.data.generators.claims_generator
```

### Train Model

```bash
python -m src.models.train_xgboost --config configs/xgboost_config.yaml
```

### Run API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/predict` | POST | Single patient prediction |
| `/batch_predict` | POST | Batch predictions (max 1000) |
| `/explain/{patient_id}` | GET | SHAP explanation |

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v --cov

# Run specific test suite
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/e2e/ -v
```

## 📈 Model Performance

| Metric | Value |
|--------|-------|
| AUC-ROC | 0.83 |
| Precision | 0.68 |
| Recall | 0.75 |
| F1-Score | 0.71 |

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

## 📞 Contact

- **Project Lead**: Tawuniya R&D Team
- **Email**: research@tawuniya.com
- **Website**: https://www.tawuniya.com

---

**🌟 Tawuniya R&D Grant Project - Area 7: Risk Stratification**
