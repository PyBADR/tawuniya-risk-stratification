"""
Feature Engineering Pipeline for Tawuniya Risk Stratification
Builds feature matrix from raw patient, claims, pharmacy, and lab data
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import logging
import json
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FeatureEngineer(ABC):
    """Abstract base class for feature engineering"""
    
    @abstractmethod
    def extract(self, **kwargs) -> pd.DataFrame:
        """Extract features from raw data"""
        pass
    
    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """Return list of feature names"""
        pass
    
    @abstractmethod
    def get_feature_metadata(self) -> Dict:
        """Return feature descriptions and types"""
        pass


class DemographicFeatures(FeatureEngineer):
    """Extract patient demographic features"""
    
    def __init__(self):
        self.feature_names = [
            'age_numeric', 'is_senior', 'is_child', 'gender_male',
            'nationality_saudi', 'enrollment_days'
        ]
    
    def extract(self, patients: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Extract demographic features from patients DataFrame
        
        Features:
        - age_numeric: Numeric age (midpoint of age_group)
        - is_senior: Binary flag (age >= 60)
        - is_child: Binary flag (age <= 17)
        - gender_male: Binary encoded
        - nationality_saudi: Binary encoded
        - enrollment_days: Days since enrollment
        """
        logger.info("Extracting demographic features...")
        
        features = pd.DataFrame(index=patients['patient_id'])
        
        # Age mapping
        age_map = {
            '0-17': 10, '18-25': 21, '26-35': 30,
            '36-45': 40, '46-55': 50, '56-65': 60, '66+': 70
        }
        features['age_numeric'] = patients.set_index('patient_id')['age_group'].map(age_map)
        features['is_senior'] = (features['age_numeric'] >= 60).astype(int)
        features['is_child'] = (features['age_numeric'] <= 17).astype(int)
        
        # Gender (handle Arabic)
        patients_indexed = patients.set_index('patient_id')
        features['gender_male'] = patients_indexed['gender'].apply(
            lambda x: 1 if x in ['ذكر', 'Male', 'M'] else 0
        )
        
        # Nationality
        features['nationality_saudi'] = patients_indexed['nationality'].apply(
            lambda x: 1 if x in ['سعودي', 'Saudi'] else 0
        )
        
        # Enrollment days
        today = pd.Timestamp.now()
        enrollment_dates = pd.to_datetime(patients_indexed['enrollment_date'])
        features['enrollment_days'] = (today - enrollment_dates).dt.days
        
        logger.info(f"Extracted {len(self.feature_names)} demographic features")
        return features
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names
    
    def get_feature_metadata(self) -> Dict:
        return {
            'age_numeric': {'type': 'numeric', 'range': [0, 100], 'description': 'Patient age in years'},
            'is_senior': {'type': 'binary', 'description': 'Age >= 60 years'},
            'is_child': {'type': 'binary', 'description': 'Age <= 17 years'},
            'gender_male': {'type': 'binary', 'description': 'Gender is male'},
            'nationality_saudi': {'type': 'binary', 'description': 'Saudi nationality'},
            'enrollment_days': {'type': 'numeric', 'description': 'Days since enrollment'}
        }


class UtilizationFeatures(FeatureEngineer):
    """Healthcare utilization patterns"""
    
    def __init__(self, lookback_days: int = 365):
        self.lookback_days = lookback_days
        self.feature_names = [
            'num_claims', 'total_cost', 'avg_cost', 'std_cost', 'max_cost',
            'claims_per_month', 'cost_volatility', 'er_visits', 'inpatient_stays',
            'days_since_last_claim'
        ]
    
    def extract(self, claims: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Extract utilization features from claims DataFrame
        """
        logger.info("Extracting utilization features...")
        
        # Convert dates
        claims['claim_date'] = pd.to_datetime(claims['claim_date'])
        
        # Filter to lookback window
        cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=self.lookback_days)
        recent_claims = claims[claims['claim_date'] >= cutoff_date].copy()
        
        # Aggregate by patient
        agg_funcs = {
            'claim_id': 'count',
            'total_cost': ['sum', 'mean', 'std', 'max']
        }
        
        features = recent_claims.groupby('patient_id').agg(agg_funcs)
        features.columns = ['num_claims', 'total_cost', 'avg_cost', 'std_cost', 'max_cost']
        
        # Fill NaN std with 0
        features['std_cost'] = features['std_cost'].fillna(0)
        
        # Claims per month
        features['claims_per_month'] = features['num_claims'] / (self.lookback_days / 30)
        
        # Cost volatility (coefficient of variation)
        features['cost_volatility'] = features['std_cost'] / (features['avg_cost'] + 1)
        
        # ER visits (check claim_type column)
        if 'claim_type' in recent_claims.columns:
            er_counts = recent_claims[recent_claims['claim_type'].str.contains('طوارئ|ER|Emergency', na=False, case=False)].groupby('patient_id').size()
            features['er_visits'] = er_counts.reindex(features.index, fill_value=0)
            
            inpatient_counts = recent_claims[recent_claims['claim_type'].str.contains('داخل|Inpatient|Hospital', na=False, case=False)].groupby('patient_id').size()
            features['inpatient_stays'] = inpatient_counts.reindex(features.index, fill_value=0)
        else:
            features['er_visits'] = 0
            features['inpatient_stays'] = 0
        
        # Days since last claim
        last_claim = recent_claims.groupby('patient_id')['claim_date'].max()
        features['days_since_last_claim'] = (pd.Timestamp.now() - last_claim).dt.days
        
        logger.info(f"Extracted {len(self.feature_names)} utilization features")
        return features
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names
    
    def get_feature_metadata(self) -> Dict:
        return {
            'num_claims': {'type': 'numeric', 'description': 'Total claims count'},
            'total_cost': {'type': 'numeric', 'description': 'Sum of all costs (SAR)'},
            'avg_cost': {'type': 'numeric', 'description': 'Mean cost per claim'},
            'std_cost': {'type': 'numeric', 'description': 'Standard deviation of costs'},
            'max_cost': {'type': 'numeric', 'description': 'Maximum single claim cost'},
            'claims_per_month': {'type': 'numeric', 'description': 'Average monthly claim frequency'},
            'cost_volatility': {'type': 'numeric', 'description': 'Coefficient of variation (std/mean)'},
            'er_visits': {'type': 'numeric', 'description': 'Emergency room visit count'},
            'inpatient_stays': {'type': 'numeric', 'description': 'Hospital admission count'},
            'days_since_last_claim': {'type': 'numeric', 'description': 'Recency of last claim'}
        }


class ChronicDiseaseFeatures(FeatureEngineer):
    """Comorbidity and chronic condition flags"""
    
    CHRONIC_CONDITIONS = {
        'diabetes': ['E10', 'E11', 'E13', 'E14'],
        'hypertension': ['I10', 'I11', 'I12', 'I13', 'I15'],
        'copd': ['J44'],
        'asthma': ['J45', 'J46'],
        'heart_disease': ['I20', 'I21', 'I22', 'I24', 'I25'],
        'ckd': ['N18', 'N19'],
        'cancer': ['C'],  # All C codes
        'stroke': ['I60', 'I61', 'I63', 'I64'],
    }
    
    CHARLSON_WEIGHTS = {
        'MI': (1, ['I21', 'I22', 'I25.2']),
        'CHF': (1, ['I50']),
        'PVD': (1, ['I70', 'I71', 'I73']),
        'CVD': (1, ['I60', 'I61', 'I63', 'I64', 'G45']),
        'Dementia': (1, ['F00', 'F01', 'F02', 'F03', 'G30']),
        'COPD': (1, ['J44', 'J43', 'J45', 'J46']),
        'Rheumatic': (1, ['M05', 'M06', 'M32', 'M33', 'M34']),
        'PUD': (1, ['K25', 'K26', 'K27', 'K28']),
        'Liver_mild': (1, ['K70', 'K73', 'K74']),
        'Diabetes_uncomp': (1, ['E10.0', 'E10.1', 'E11.0', 'E11.1']),
        'Diabetes_comp': (2, ['E10.2', 'E10.3', 'E10.4', 'E11.2', 'E11.3', 'E11.4']),
        'Hemiplegia': (2, ['G81', 'G82']),
        'CKD': (2, ['N18', 'N19']),
        'Cancer': (2, ['C']),
        'Liver_severe': (3, ['K72', 'K76.6', 'K76.7']),
        'Metastatic': (6, ['C77', 'C78', 'C79', 'C80']),
        'AIDS': (6, ['B20', 'B21', 'B22', 'B23', 'B24']),
    }
    
    def __init__(self):
        self.feature_names = [
            'has_diabetes', 'has_hypertension', 'has_copd', 'has_asthma',
            'has_heart_disease', 'has_ckd', 'has_cancer', 'has_stroke',
            'chronic_disease_count', 'charlson_index'
        ]
    
    def extract(self, claims: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Extract chronic disease features from claims"""
        logger.info("Extracting chronic disease features...")
        
        # Get all diagnoses per patient
        patient_dx = claims.groupby('patient_id')['primary_diagnosis'].apply(list).reset_index()
        patient_dx = patient_dx.set_index('patient_id')
        
        features = pd.DataFrame(index=patient_dx.index)
        
        # Check each chronic condition
        for disease, codes in self.CHRONIC_CONDITIONS.items():
            features[f'has_{disease}'] = patient_dx['primary_diagnosis'].apply(
                lambda dx_list: int(any(self._matches_code(dx, codes) for dx in dx_list if pd.notna(dx)))
            )
        
        # Count total chronic conditions
        chronic_cols = [col for col in features.columns if col.startswith('has_')]
        features['chronic_disease_count'] = features[chronic_cols].sum(axis=1)
        
        # Charlson Comorbidity Index
        features['charlson_index'] = patient_dx['primary_diagnosis'].apply(self._compute_charlson)
        
        logger.info(f"Extracted {len(self.feature_names)} chronic disease features")
        return features
    
    def _matches_code(self, diagnosis: str, code_prefixes: List[str]) -> bool:
        """Check if diagnosis matches any code prefix"""
        if pd.isna(diagnosis):
            return False
        diagnosis = str(diagnosis).upper()
        return any(diagnosis.startswith(prefix.upper()) for prefix in code_prefixes)
    
    def _compute_charlson(self, dx_list: List[str]) -> float:
        """Compute Charlson Comorbidity Index"""
        score = 0
        matched_conditions = set()
        
        for condition, (weight, codes) in self.CHARLSON_WEIGHTS.items():
            if condition not in matched_conditions:
                for dx in dx_list:
                    if pd.notna(dx) and self._matches_code(dx, codes):
                        score += weight
                        matched_conditions.add(condition)
                        break
        
        return float(score)
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names
    
    def get_feature_metadata(self) -> Dict:
        return {
            'has_diabetes': {'type': 'binary', 'description': 'Has diabetes diagnosis'},
            'has_hypertension': {'type': 'binary', 'description': 'Has hypertension diagnosis'},
            'has_copd': {'type': 'binary', 'description': 'Has COPD diagnosis'},
            'has_asthma': {'type': 'binary', 'description': 'Has asthma diagnosis'},
            'has_heart_disease': {'type': 'binary', 'description': 'Has heart disease diagnosis'},
            'has_ckd': {'type': 'binary', 'description': 'Has chronic kidney disease'},
            'has_cancer': {'type': 'binary', 'description': 'Has cancer diagnosis'},
            'has_stroke': {'type': 'binary', 'description': 'Has stroke history'},
            'chronic_disease_count': {'type': 'numeric', 'range': [0, 8], 'description': 'Number of chronic conditions'},
            'charlson_index': {'type': 'numeric', 'range': [0, 30], 'description': 'Charlson Comorbidity Index'}
        }


class MedicationFeatures(FeatureEngineer):
    """Pharmacy utilization and adherence"""
    
    def __init__(self):
        self.feature_names = [
            'num_unique_medications', 'polypharmacy_flag', 'total_rx_cost',
            'num_fills', 'avg_days_supply'
        ]
    
    def extract(self, pharmacy: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Extract medication features from pharmacy claims"""
        logger.info("Extracting medication features...")
        
        # Aggregate by patient
        features = pharmacy.groupby('patient_id').agg({
            'medication_code': 'nunique',
            'cost': 'sum',
            'days_supply': 'mean',
            'rx_id': 'count'
        })
        
        features.columns = ['num_unique_medications', 'total_rx_cost', 'avg_days_supply', 'num_fills']
        
        # Polypharmacy (>= 5 unique medications)
        features['polypharmacy_flag'] = (features['num_unique_medications'] >= 5).astype(int)
        
        # Reorder columns
        features = features[self.feature_names]
        
        logger.info(f"Extracted {len(self.feature_names)} medication features")
        return features
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names
    
    def get_feature_metadata(self) -> Dict:
        return {
            'num_unique_medications': {'type': 'numeric', 'description': 'Distinct medications'},
            'polypharmacy_flag': {'type': 'binary', 'description': '>= 5 concurrent medications'},
            'total_rx_cost': {'type': 'numeric', 'description': 'Total pharmacy spend (SAR)'},
            'num_fills': {'type': 'numeric', 'description': 'Number of prescription fills'},
            'avg_days_supply': {'type': 'numeric', 'description': 'Average days supply per fill'}
        }


class LabFeatures(FeatureEngineer):
    """Laboratory test features"""
    
    def __init__(self):
        self.feature_names = [
            'num_lab_tests', 'abnormal_lab_count', 'abnormal_lab_ratio',
            'latest_hba1c', 'latest_glucose', 'latest_creatinine'
        ]
    
    def extract(self, labs: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Extract lab features"""
        logger.info("Extracting lab features...")
        
        # Total tests and abnormal counts
        lab_counts = labs.groupby('patient_id').agg({
            'result_id': 'count',
            'is_abnormal': 'sum'
        })
        lab_counts.columns = ['num_lab_tests', 'abnormal_lab_count']
        lab_counts['abnormal_lab_ratio'] = lab_counts['abnormal_lab_count'] / lab_counts['num_lab_tests']
        
        # Get latest values for key tests
        labs['result_date'] = pd.to_datetime(labs['result_date'])
        labs_sorted = labs.sort_values('result_date', ascending=False)
        
        # Latest HbA1c
        hba1c = labs_sorted[labs_sorted['test_code'].str.contains('HbA1c|A1C', case=False, na=False)]
        latest_hba1c = hba1c.groupby('patient_id')['result_value'].first()
        
        # Latest Glucose
        glucose = labs_sorted[labs_sorted['test_code'].str.contains('Glucose|GLU', case=False, na=False)]
        latest_glucose = glucose.groupby('patient_id')['result_value'].first()
        
        # Latest Creatinine
        creatinine = labs_sorted[labs_sorted['test_code'].str.contains('Creatinine|CREAT', case=False, na=False)]
        latest_creatinine = creatinine.groupby('patient_id')['result_value'].first()
        
        # Combine
        features = lab_counts.copy()
        features['latest_hba1c'] = latest_hba1c.reindex(features.index)
        features['latest_glucose'] = latest_glucose.reindex(features.index)
        features['latest_creatinine'] = latest_creatinine.reindex(features.index)
        
        logger.info(f"Extracted {len(self.feature_names)} lab features")
        return features
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names
    
    def get_feature_metadata(self) -> Dict:
        return {
            'num_lab_tests': {'type': 'numeric', 'description': 'Total lab tests'},
            'abnormal_lab_count': {'type': 'numeric', 'description': 'Number of abnormal results'},
            'abnormal_lab_ratio': {'type': 'numeric', 'range': [0, 1], 'description': 'Ratio of abnormal results'},
            'latest_hba1c': {'type': 'numeric', 'description': 'Most recent HbA1c value'},
            'latest_glucose': {'type': 'numeric', 'description': 'Most recent glucose value'},
            'latest_creatinine': {'type': 'numeric', 'description': 'Most recent creatinine value'}
        }


class FeaturePipeline:
    """Orchestrate all feature engineering"""
    
    def __init__(self, data_dir: str = 'data/raw', output_dir: str = 'data/processed'):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.engineers = [
            DemographicFeatures(),
            UtilizationFeatures(),
            ChronicDiseaseFeatures(),
            MedicationFeatures(),
            LabFeatures(),
        ]
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load raw data from CSV files"""
        logger.info("Loading raw data...")
        
        patients = pd.read_csv(self.data_dir / 'patients.csv')
        claims = pd.read_csv(self.data_dir / 'claims.csv')
        pharmacy = pd.read_csv(self.data_dir / 'pharmacy_claims.csv')
        labs = pd.read_csv(self.data_dir / 'lab_results.csv')
        
        logger.info(f"Loaded: {len(patients)} patients, {len(claims)} claims, {len(pharmacy)} pharmacy, {len(labs)} labs")
        return patients, claims, pharmacy, labs
    
    def build_feature_matrix(self) -> pd.DataFrame:
        """Build complete feature matrix"""
        logger.info("Building feature matrix...")
        
        # Load raw data
        patients, claims, pharmacy, labs = self.load_data()
        
        # Get all patient IDs
        all_patient_ids = patients['patient_id'].unique()
        
        # Extract features from each engineer
        feature_dfs = []
        
        # Demographics
        demo_features = self.engineers[0].extract(patients=patients)
        feature_dfs.append(demo_features)
        
        # Utilization
        util_features = self.engineers[1].extract(claims=claims)
        feature_dfs.append(util_features)
        
        # Chronic diseases
        chronic_features = self.engineers[2].extract(claims=claims)
        feature_dfs.append(chronic_features)
        
        # Medications
        med_features = self.engineers[3].extract(pharmacy=pharmacy)
        feature_dfs.append(med_features)
        
        # Labs
        lab_features = self.engineers[4].extract(labs=labs)
        feature_dfs.append(lab_features)
        
        # Merge all features
        logger.info("Merging all features...")
        feature_matrix = feature_dfs[0]
        for df in feature_dfs[1:]:
            feature_matrix = feature_matrix.join(df, how='left')
        
        # Fill missing values with 0
        feature_matrix = feature_matrix.fillna(0)
        
        # Add target variable
        feature_matrix = self._add_target(feature_matrix, claims)
        
        # Reset index to make patient_id a column
        feature_matrix = feature_matrix.reset_index()
        
        # Save
        output_path = self.output_dir / 'feature_matrix.csv'
        feature_matrix.to_csv(output_path, index=False)
        logger.info(f"Saved feature matrix to {output_path}")
        logger.info(f"Shape: {feature_matrix.shape}")
        
        # Generate feature dictionary
        self._save_feature_dictionary()
        
        return feature_matrix
    
    def _add_target(self, features: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
        """Add high_risk target variable (top 10% by cost)"""
        logger.info("Adding target variable...")
        
        # Calculate total costs per patient
        patient_costs = claims.groupby('patient_id')['total_cost'].sum()
        threshold = patient_costs.quantile(0.90)  # Top 10%
        
        logger.info(f"High-risk threshold (90th percentile): {threshold:.2f} SAR")
        
        # Create target
        high_risk = (patient_costs > threshold).astype(int)
        features['high_risk'] = high_risk.reindex(features.index).fillna(0).astype(int)
        
        # Log class distribution
        n_high_risk = features['high_risk'].sum()
        n_total = len(features)
        logger.info(f"Target distribution: {n_high_risk} high-risk ({n_high_risk/n_total*100:.1f}%)")
        
        return features
    
    def _save_feature_dictionary(self):
        """Save feature metadata to JSON"""
        feature_dict = {}
        
        for engineer in self.engineers:
            metadata = engineer.get_feature_metadata()
            feature_dict.update(metadata)
        
        # Add target
        feature_dict['high_risk'] = {
            'type': 'binary',
            'description': 'Target variable: top 10% by total cost'
        }
        
        output_path = self.output_dir / 'feature_dictionary.json'
        with open(output_path, 'w') as f:
            json.dump(feature_dict, f, indent=2)
        
        logger.info(f"Saved feature dictionary to {output_path}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Build feature matrix for risk stratification')
    parser.add_argument('--data-dir', default='data/raw', help='Directory with raw data')
    parser.add_argument('--output-dir', default='data/processed', help='Output directory')
    args = parser.parse_args()
    
    pipeline = FeaturePipeline(data_dir=args.data_dir, output_dir=args.output_dir)
    feature_matrix = pipeline.build_feature_matrix()
    
    print(f"\n✅ Feature matrix built successfully!")
    print(f"   Shape: {feature_matrix.shape}")
    print(f"   Features: {feature_matrix.shape[1] - 2}")  # Exclude patient_id and target
    print(f"   Saved to: {args.output_dir}/feature_matrix.csv")


if __name__ == '__main__':
    main()
