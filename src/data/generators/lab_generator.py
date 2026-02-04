"""
Lab Results Generator for Tawuniya Risk Stratification Project.

Generates ~500,000 synthetic lab results with realistic patterns:
- Labs correlated with diagnoses
- Realistic reference ranges
- Abnormal values for chronic conditions
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import uuid
from tqdm import tqdm
import json
import os

# Set random seed for reproducibility
np.random.seed(42)

# Lab test catalog
LAB_TESTS = [
    # Diabetes labs
    {"code": "HBA1C", "name_en": "Hemoglobin A1c", "name_ar": "الهيموجلوبين السكري", "unit": "%", "ref_low": 4.0, "ref_high": 5.6, "diagnoses": ["E11", "E10", "E13", "E14"]},
    {"code": "GLU_F", "name_en": "Fasting Glucose", "name_ar": "سكر الدم الصائم", "unit": "mg/dL", "ref_low": 70, "ref_high": 100, "diagnoses": ["E11", "E10", "R73"]},
    {"code": "GLU_R", "name_en": "Random Glucose", "name_ar": "سكر الدم العشوائي", "unit": "mg/dL", "ref_low": 70, "ref_high": 140, "diagnoses": ["E11", "E10"]},
    
    # Lipid panel
    {"code": "CHOL_T", "name_en": "Total Cholesterol", "name_ar": "الكوليسترول الكلي", "unit": "mg/dL", "ref_low": 0, "ref_high": 200, "diagnoses": ["E78", "I25", "E11"]},
    {"code": "LDL", "name_en": "LDL Cholesterol", "name_ar": "الكوليسترول الضار", "unit": "mg/dL", "ref_low": 0, "ref_high": 100, "diagnoses": ["E78", "I25"]},
    {"code": "HDL", "name_en": "HDL Cholesterol", "name_ar": "الكوليسترول النافع", "unit": "mg/dL", "ref_low": 40, "ref_high": 999, "diagnoses": ["E78", "I25"]},
    {"code": "TG", "name_en": "Triglycerides", "name_ar": "الدهون الثلاثية", "unit": "mg/dL", "ref_low": 0, "ref_high": 150, "diagnoses": ["E78", "E11"]},
    
    # Kidney function
    {"code": "CREAT", "name_en": "Creatinine", "name_ar": "الكرياتينين", "unit": "mg/dL", "ref_low": 0.6, "ref_high": 1.2, "diagnoses": ["N18", "N19", "I10", "E11"]},
    {"code": "BUN", "name_en": "Blood Urea Nitrogen", "name_ar": "نيتروجين اليوريا", "unit": "mg/dL", "ref_low": 7, "ref_high": 20, "diagnoses": ["N18", "N19"]},
    {"code": "EGFR", "name_en": "eGFR", "name_ar": "معدل الترشيح الكبيبي", "unit": "mL/min/1.73m2", "ref_low": 90, "ref_high": 999, "diagnoses": ["N18", "N19", "E11"]},
    
    # Liver function
    {"code": "ALT", "name_en": "ALT (SGPT)", "name_ar": "إنزيم الكبد ALT", "unit": "U/L", "ref_low": 7, "ref_high": 56, "diagnoses": ["K70", "K74", "K76"]},
    {"code": "AST", "name_en": "AST (SGOT)", "name_ar": "إنزيم الكبد AST", "unit": "U/L", "ref_low": 10, "ref_high": 40, "diagnoses": ["K70", "K74", "K76"]},
    {"code": "ALP", "name_en": "Alkaline Phosphatase", "name_ar": "الفوسفاتاز القلوي", "unit": "U/L", "ref_low": 44, "ref_high": 147, "diagnoses": ["K70", "M81"]},
    {"code": "TBIL", "name_en": "Total Bilirubin", "name_ar": "البيليروبين الكلي", "unit": "mg/dL", "ref_low": 0.1, "ref_high": 1.2, "diagnoses": ["K70", "K83"]},
    
    # Complete blood count
    {"code": "HGB", "name_en": "Hemoglobin", "name_ar": "الهيموجلوبين", "unit": "g/dL", "ref_low": 12.0, "ref_high": 17.5, "diagnoses": ["D50", "D64", "D56"]},
    {"code": "WBC", "name_en": "White Blood Cells", "name_ar": "كريات الدم البيضاء", "unit": "x10^9/L", "ref_low": 4.5, "ref_high": 11.0, "diagnoses": ["J06", "J18", "A09"]},
    {"code": "PLT", "name_en": "Platelets", "name_ar": "الصفائح الدموية", "unit": "x10^9/L", "ref_low": 150, "ref_high": 400, "diagnoses": ["D69", "D70"]},
    
    # Thyroid
    {"code": "TSH", "name_en": "TSH", "name_ar": "هرمون الغدة الدرقية", "unit": "mIU/L", "ref_low": 0.4, "ref_high": 4.0, "diagnoses": ["E03", "E05", "E04"]},
    {"code": "T4_F", "name_en": "Free T4", "name_ar": "هرمون T4 الحر", "unit": "ng/dL", "ref_low": 0.8, "ref_high": 1.8, "diagnoses": ["E03", "E05"]},
    
    # Vitamins
    {"code": "VIT_D", "name_en": "Vitamin D", "name_ar": "فيتامين د", "unit": "ng/mL", "ref_low": 30, "ref_high": 100, "diagnoses": ["E55", "M81", "M80"]},
    {"code": "VIT_B12", "name_en": "Vitamin B12", "name_ar": "فيتامين ب12", "unit": "pg/mL", "ref_low": 200, "ref_high": 900, "diagnoses": ["D51", "E53"]},
    
    # Electrolytes
    {"code": "NA", "name_en": "Sodium", "name_ar": "الصوديوم", "unit": "mEq/L", "ref_low": 136, "ref_high": 145, "diagnoses": ["E87", "N18"]},
    {"code": "K", "name_en": "Potassium", "name_ar": "البوتاسيوم", "unit": "mEq/L", "ref_low": 3.5, "ref_high": 5.0, "diagnoses": ["E87", "N18", "I10"]},
    
    # Cardiac markers
    {"code": "TROP_I", "name_en": "Troponin I", "name_ar": "تروبونين", "unit": "ng/mL", "ref_low": 0, "ref_high": 0.04, "diagnoses": ["I21", "I20"]},
    {"code": "BNP", "name_en": "BNP", "name_ar": "الببتيد الدماغي", "unit": "pg/mL", "ref_low": 0, "ref_high": 100, "diagnoses": ["I50", "I11"]},
]


def generate_lab_results(n_target: int = 500000) -> pd.DataFrame:
    """Generate synthetic lab results."""
    
    print("🔬 Generating lab results...")
    
    # Load patients and claims
    patients_path = "data/raw/patients.csv"
    claims_path = "data/raw/claims.csv"
    
    if not os.path.exists(patients_path):
        raise FileNotFoundError(f"Patients file not found: {patients_path}")
    
    patients = pd.read_csv(patients_path)
    print(f"📊 Loaded {len(patients)} patients")
    
    # Get patient diagnoses
    if os.path.exists(claims_path):
        claims = pd.read_csv(claims_path, usecols=['patient_id', 'primary_diagnosis'])
        patient_diagnoses = claims.groupby('patient_id')['primary_diagnosis'].apply(list).to_dict()
        print(f"📊 Loaded diagnoses for {len(patient_diagnoses)} patients")
    else:
        patient_diagnoses = {}
    
    lab_results = []
    
    # Calculate labs per patient (average ~5 per patient for 500K total)
    avg_labs_per_patient = n_target / len(patients)
    
    for _, patient in tqdm(patients.iterrows(), total=len(patients), desc="Generating lab results"):
        patient_id = patient['patient_id']
        
        # Get patient's diagnoses
        diagnoses = patient_diagnoses.get(patient_id, [])
        
        # Determine number of lab tests
        has_chronic = any(dx in ['E11', 'I10', 'N18', 'E78', 'I25'] for dx in diagnoses if isinstance(dx, str))
        
        if has_chronic:
            n_labs = np.random.poisson(lam=8)  # More for chronic patients
        else:
            n_labs = np.random.poisson(lam=4)  # Fewer for others
        
        n_labs = max(1, min(n_labs, 25))  # Between 1 and 25
        
        # Generate lab results
        for _ in range(n_labs):
            # Select lab test based on diagnoses
            if diagnoses and np.random.random() < 0.6:
                matching_labs = [l for l in LAB_TESTS if any(dx in l['diagnoses'] for dx in diagnoses if isinstance(dx, str))]
                if matching_labs:
                    lab = np.random.choice(matching_labs)
                else:
                    lab = np.random.choice(LAB_TESTS)
            else:
                lab = np.random.choice(LAB_TESTS)
            
            # Generate result ID
            result_id = f"LAB_{uuid.uuid4().hex[:12].upper()}"
            
            # Random date in last 2 years
            days_ago = np.random.randint(0, 730)
            result_date = datetime.now() - timedelta(days=days_ago)
            
            # Generate value based on whether patient has related diagnosis
            has_related_dx = any(dx in lab['diagnoses'] for dx in diagnoses if isinstance(dx, str))
            
            if has_related_dx and np.random.random() < 0.6:
                # 60% chance of abnormal value for patients with related diagnosis
                if lab['code'] in ['HBA1C', 'GLU_F', 'GLU_R', 'CHOL_T', 'LDL', 'TG', 'CREAT', 'BUN', 'ALT', 'AST', 'TSH']:
                    # High abnormal
                    value = np.random.uniform(lab['ref_high'], lab['ref_high'] * 1.5)
                elif lab['code'] in ['HDL', 'EGFR', 'HGB', 'VIT_D', 'VIT_B12']:
                    # Low abnormal
                    value = np.random.uniform(lab['ref_low'] * 0.5, lab['ref_low'])
                else:
                    # Normal
                    value = np.random.uniform(lab['ref_low'], lab['ref_high'])
            else:
                # Normal value with some variation
                mean = (lab['ref_low'] + lab['ref_high']) / 2
                std = (lab['ref_high'] - lab['ref_low']) / 4
                value = np.random.normal(mean, std)
                value = max(0, value)  # No negative values
            
            # Determine if abnormal
            is_abnormal = value < lab['ref_low'] or value > lab['ref_high']
            
            lab_results.append({
                'result_id': result_id,
                'patient_id': patient_id,
                'test_code': lab['code'],
                'test_name': lab['name_en'],
                'result_value': round(value, 2),
                'unit': lab['unit'],
                'reference_low': lab['ref_low'],
                'reference_high': lab['ref_high'],
                'is_abnormal': int(is_abnormal),
                'result_date': result_date.strftime('%Y-%m-%d'),
                'ordering_provider': f"DR_{np.random.randint(1, 1000):05d}",
                'facility_id': f"FAC_{np.random.randint(1, 100):03d}",
            })
    
    df = pd.DataFrame(lab_results)
    print(f"✅ Generated {len(df)} lab results")
    
    return df


def save_lab_results(df: pd.DataFrame):
    """Save lab results to CSV."""
    
    output_path = "data/raw/lab_results.csv"
    df.to_csv(output_path, index=False)
    print(f"💾 Saved to {output_path}")
    
    # Save statistics
    stats = {
        'total_results': len(df),
        'unique_patients': df['patient_id'].nunique(),
        'unique_tests': df['test_code'].nunique(),
        'abnormal_rate': float(df['is_abnormal'].mean()),
        'tests_per_patient': float(len(df) / df['patient_id'].nunique()),
        'generated_at': datetime.now().isoformat()
    }
    
    stats_path = "outputs/reports/lab_stats.json"
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"📊 Statistics saved to {stats_path}")
    
    return stats


if __name__ == "__main__":
    # Generate lab results
    df = generate_lab_results(n_target=500000)
    
    # Save to CSV
    stats = save_lab_results(df)
    
    print("\n📊 Lab Results Statistics:")
    print(f"   Total results: {stats['total_results']:,}")
    print(f"   Unique patients: {stats['unique_patients']:,}")
    print(f"   Unique tests: {stats['unique_tests']}")
    print(f"   Abnormal rate: {stats['abnormal_rate']*100:.1f}%")
    print(f"   Tests per patient: {stats['tests_per_patient']:.1f}")
