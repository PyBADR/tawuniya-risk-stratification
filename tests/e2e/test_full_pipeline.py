"""
End-to-End Integration Tests for Tawuniya Risk Stratification Pipeline
========================================================================

Tests the complete pipeline from data generation to API prediction.

Run with: pytest tests/e2e/test_full_pipeline.py -v
"""

import pytest
import pandas as pd
import numpy as np
import joblib
import requests
import json
import os
from pathlib import Path
from sqlalchemy import create_engine, text

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent


class TestDatabaseIntegration:
    """Test database connectivity and data integrity"""
    
    @pytest.fixture
    def db_engine(self):
        """Create database connection"""
        db_url = os.getenv(
            'DATABASE_URL', 
            'postgresql://postgres:password@localhost:5432/postgres'
        )
        return create_engine(db_url)
    
    def test_database_connection(self, db_engine):
        """Test PostgreSQL connection"""
        with db_engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            assert result.fetchone()[0] == 1
    
    def test_patients_table_exists(self, db_engine):
        """Test patients table has data"""
        with db_engine.connect() as conn:
            result = conn.execute(text("SELECT COUNT(*) FROM patients"))
            count = result.fetchone()[0]
            assert count >= 100000, f"Expected 100K+ patients, got {count}"
    
    def test_claims_table_exists(self, db_engine):
        """Test claims table has data"""
        with db_engine.connect() as conn:
            result = conn.execute(text("SELECT COUNT(*) FROM claims"))
            count = result.fetchone()[0]
            assert count >= 1000000, f"Expected 1M+ claims, got {count}"
    
    def test_referential_integrity(self, db_engine):
        """Test all claims reference valid patients"""
        with db_engine.connect() as conn:
            result = conn.execute(text("""
                SELECT COUNT(*) FROM claims c
                LEFT JOIN patients p ON c.patient_id = p.patient_id
                WHERE p.patient_id IS NULL
            """))
            orphan_count = result.fetchone()[0]
            assert orphan_count == 0, f"Found {orphan_count} orphan claims"


class TestFeatureMatrix:
    """Test feature engineering output"""
    
    @pytest.fixture
    def feature_matrix(self):
        """Load feature matrix"""
        path = PROJECT_ROOT / 'data' / 'processed' / 'feature_matrix.csv'
        if path.exists():
            return pd.read_csv(path)
        return None
    
    def test_feature_matrix_exists(self, feature_matrix):
        """Test feature matrix file exists"""
        assert feature_matrix is not None, "Feature matrix not found"
    
    def test_feature_matrix_shape(self, feature_matrix):
        """Test feature matrix has expected dimensions"""
        if feature_matrix is not None:
            assert feature_matrix.shape[0] >= 100000, f"Expected 100K+ rows, got {feature_matrix.shape[0]}"
            assert feature_matrix.shape[1] >= 25, f"Expected 25+ features, got {feature_matrix.shape[1]}"
    
    def test_no_missing_values(self, feature_matrix):
        """Test no missing values in key features"""
        if feature_matrix is not None:
            # Check critical columns
            critical_cols = ['patient_id', 'high_risk']
            for col in critical_cols:
                if col in feature_matrix.columns:
                    assert feature_matrix[col].isna().sum() == 0, f"Missing values in {col}"
    
    def test_target_distribution(self, feature_matrix):
        """Test target variable is approximately 10% positive"""
        if feature_matrix is not None and 'high_risk' in feature_matrix.columns:
            positive_rate = feature_matrix['high_risk'].mean()
            assert 0.05 <= positive_rate <= 0.15, f"Expected ~10% positive, got {positive_rate:.1%}"


class TestModelArtifacts:
    """Test model files and performance"""
    
    @pytest.fixture
    def model(self):
        """Load trained model"""
        path = PROJECT_ROOT / 'models' / 'xgboost_model_latest.pkl'
        if path.exists():
            return joblib.load(path)
        return None
    
    @pytest.fixture
    def scaler(self):
        """Load scaler"""
        path = PROJECT_ROOT / 'models' / 'scaler_latest.pkl'
        if path.exists():
            return joblib.load(path)
        return None
    
    @pytest.fixture
    def feature_names(self):
        """Load feature names"""
        path = PROJECT_ROOT / 'models' / 'feature_names_latest.pkl'
        if path.exists():
            return joblib.load(path)
        return None
    
    def test_model_exists(self, model):
        """Test model file exists"""
        assert model is not None, "Model file not found"
    
    def test_scaler_exists(self, scaler):
        """Test scaler file exists"""
        assert scaler is not None, "Scaler file not found"
    
    def test_feature_names_exist(self, feature_names):
        """Test feature names file exists"""
        assert feature_names is not None, "Feature names file not found"
    
    def test_model_can_predict(self, model, scaler, feature_names):
        """Test model can make predictions"""
        if model is not None and scaler is not None and feature_names is not None:
            # Create dummy input
            n_features = len(feature_names)
            X_dummy = np.random.randn(1, n_features)
            X_scaled = scaler.transform(X_dummy)
            
            # Predict
            proba = model.predict_proba(X_scaled)
            
            assert proba.shape == (1, 2), f"Expected shape (1, 2), got {proba.shape}"
            assert 0 <= proba[0, 1] <= 1, f"Probability out of range: {proba[0, 1]}"


class TestAPIEndpoints:
    """Test FastAPI endpoints"""
    
    BASE_URL = "http://localhost:8000"
    
    @pytest.fixture
    def api_available(self):
        """Check if API is running"""
        try:
            response = requests.get(f"{self.BASE_URL}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def test_health_endpoint(self, api_available):
        """Test /health endpoint"""
        if not api_available:
            pytest.skip("API not running")
        
        response = requests.get(f"{self.BASE_URL}/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data['status'] == 'healthy'
        assert data['model_loaded'] == True
    
    def test_root_endpoint(self, api_available):
        """Test / endpoint"""
        if not api_available:
            pytest.skip("API not running")
        
        response = requests.get(f"{self.BASE_URL}/")
        assert response.status_code == 200
        
        data = response.json()
        assert data['status'] == 'operational'
    
    def test_predict_endpoint(self, api_available):
        """Test /predict endpoint"""
        if not api_available:
            pytest.skip("API not running")
        
        # Sample patient features
        payload = {
            "features": {
                "age_numeric": 55,
                "is_senior": 0,
                "gender_male": 1,
                "nationality_saudi": 1,
                "num_claims": 12,
                "total_cost": 15000.50,
                "avg_cost": 1250.04,
                "claims_per_month": 1.0,
                "has_diabetes": 1,
                "has_hypertension": 1,
                "has_copd": 0,
                "has_asthma": 0,
                "has_heart_disease": 0,
                "chronic_disease_count": 2,
                "charlson_index": 2.0,
                "num_unique_medications": 3,
                "polypharmacy_flag": 0,
                "medication_adherence_pdc": 0.85
            }
        }
        
        response = requests.post(f"{self.BASE_URL}/predict", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert 'risk_score' in data
        assert 0 <= data['risk_score'] <= 1
        assert data['risk_category'] in ['LOW', 'MEDIUM', 'HIGH', 'VERY_HIGH']
    
    def test_predict_invalid_input(self, api_available):
        """Test /predict with invalid input"""
        if not api_available:
            pytest.skip("API not running")
        
        # Missing required fields
        payload = {"features": {"age_numeric": 55}}
        
        response = requests.post(f"{self.BASE_URL}/predict", json=payload)
        # Should return 422 (validation error) or 400
        assert response.status_code in [400, 422]


class TestOutputFiles:
    """Test generated output files"""
    
    def test_evaluation_report_exists(self):
        """Test evaluation report PDF exists"""
        path = PROJECT_ROOT / 'outputs' / 'reports' / 'evaluation_report.pdf'
        assert path.exists(), "Evaluation report PDF not found"
    
    def test_shap_plots_exist(self):
        """Test SHAP plots exist"""
        figures_dir = PROJECT_ROOT / 'outputs' / 'figures'
        
        expected_files = ['shap_summary.png', 'shap_importance.png']
        for filename in expected_files:
            path = figures_dir / filename
            assert path.exists(), f"{filename} not found"
    
    def test_evaluation_dashboard_exists(self):
        """Test evaluation dashboard exists"""
        path = PROJECT_ROOT / 'outputs' / 'figures' / 'evaluation_dashboard.png'
        assert path.exists(), "Evaluation dashboard not found"
    
    def test_fairness_audit_exists(self):
        """Test fairness audit results exist"""
        path = PROJECT_ROOT / 'outputs' / 'reports' / 'fairness_audit.json'
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            assert 'gender' in data or 'Gender' in data, "Gender audit missing"


class TestDocumentation:
    """Test documentation files"""
    
    def test_readme_exists(self):
        """Test README.md exists"""
        path = PROJECT_ROOT / 'README.md'
        assert path.exists(), "README.md not found"
    
    def test_model_card_exists(self):
        """Test MODEL_CARD.md exists"""
        path = PROJECT_ROOT / 'docs' / 'MODEL_CARD.md'
        assert path.exists(), "MODEL_CARD.md not found"
    
    def test_api_docs_exist(self):
        """Test API documentation exists"""
        path = PROJECT_ROOT / 'docs' / 'api' / 'API_REFERENCE.md'
        assert path.exists(), "API_REFERENCE.md not found"
    
    def test_research_proposal_exists(self):
        """Test research proposal exists"""
        path = PROJECT_ROOT / 'docs' / 'research' / 'research_proposal.md'
        assert path.exists(), "research_proposal.md not found"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
