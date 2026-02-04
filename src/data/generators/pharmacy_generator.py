"""
Pharmacy Claims Generator for Tawuniya Risk Stratification Project.

Generates ~400,000 synthetic pharmacy claims with realistic patterns:
- Medications correlated with diagnoses
- Realistic costs and days supply
- Adherence patterns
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

# Medication catalog with Saudi-specific medications
MEDICATIONS = [
    # Diabetes medications
    {"code": "A10BA02", "name_en": "Metformin", "name_ar": "ميتفورمين", "category": "Antidiabetic", "avg_cost": 45, "days_supply": 30, "diagnoses": ["E11", "E10", "E13", "E14"]},
    {"code": "A10BB01", "name_en": "Glibenclamide", "name_ar": "غليبنكلاميد", "category": "Antidiabetic", "avg_cost": 35, "days_supply": 30, "diagnoses": ["E11", "E10"]},
    {"code": "A10BJ02", "name_en": "Liraglutide", "name_ar": "ليراجلوتيد", "category": "Antidiabetic", "avg_cost": 850, "days_supply": 30, "diagnoses": ["E11"]},
    {"code": "A10AE04", "name_en": "Insulin Glargine", "name_ar": "أنسولين جلارجين", "category": "Insulin", "avg_cost": 320, "days_supply": 30, "diagnoses": ["E11", "E10"]},
    
    # Hypertension medications
    {"code": "C09AA02", "name_en": "Enalapril", "name_ar": "إنالابريل", "category": "ACE Inhibitor", "avg_cost": 55, "days_supply": 30, "diagnoses": ["I10", "I11", "I12", "I13", "I15"]},
    {"code": "C09CA01", "name_en": "Losartan", "name_ar": "لوسارتان", "category": "ARB", "avg_cost": 65, "days_supply": 30, "diagnoses": ["I10", "I11", "I12"]},
    {"code": "C08CA01", "name_en": "Amlodipine", "name_ar": "أملوديبين", "category": "CCB", "avg_cost": 40, "days_supply": 30, "diagnoses": ["I10", "I11", "I20", "I25"]},
    {"code": "C03AA03", "name_en": "Hydrochlorothiazide", "name_ar": "هيدروكلوروثيازيد", "category": "Diuretic", "avg_cost": 25, "days_supply": 30, "diagnoses": ["I10", "I50"]},
    
    # Cardiovascular
    {"code": "C10AA05", "name_en": "Atorvastatin", "name_ar": "أتورفاستاتين", "category": "Statin", "avg_cost": 75, "days_supply": 30, "diagnoses": ["E78", "I25", "I21", "E11"]},
    {"code": "C10AA01", "name_en": "Simvastatin", "name_ar": "سيمفاستاتين", "category": "Statin", "avg_cost": 50, "days_supply": 30, "diagnoses": ["E78", "I25"]},
    {"code": "B01AC06", "name_en": "Aspirin", "name_ar": "أسبرين", "category": "Antiplatelet", "avg_cost": 15, "days_supply": 30, "diagnoses": ["I25", "I21", "I63", "I64"]},
    {"code": "B01AC04", "name_en": "Clopidogrel", "name_ar": "كلوبيدوجريل", "category": "Antiplatelet", "avg_cost": 120, "days_supply": 30, "diagnoses": ["I21", "I63", "I25"]},
    
    # Respiratory
    {"code": "R03AC02", "name_en": "Salbutamol", "name_ar": "سالبوتامول", "category": "Bronchodilator", "avg_cost": 35, "days_supply": 30, "diagnoses": ["J45", "J44", "J46"]},
    {"code": "R03BA02", "name_en": "Budesonide", "name_ar": "بوديسونيد", "category": "Inhaled Corticosteroid", "avg_cost": 180, "days_supply": 30, "diagnoses": ["J45", "J44"]},
    {"code": "R03DC03", "name_en": "Montelukast", "name_ar": "مونتيلوكاست", "category": "Leukotriene Antagonist", "avg_cost": 95, "days_supply": 30, "diagnoses": ["J45"]},
    
    # Pain/Inflammation
    {"code": "M01AE01", "name_en": "Ibuprofen", "name_ar": "إيبوبروفين", "category": "NSAID", "avg_cost": 20, "days_supply": 14, "diagnoses": ["M54", "M79", "M25"]},
    {"code": "N02BE01", "name_en": "Paracetamol", "name_ar": "باراسيتامول", "category": "Analgesic", "avg_cost": 12, "days_supply": 7, "diagnoses": ["R50", "M54", "R51"]},
    
    # GI medications
    {"code": "A02BC01", "name_en": "Omeprazole", "name_ar": "أوميبرازول", "category": "PPI", "avg_cost": 45, "days_supply": 30, "diagnoses": ["K21", "K25", "K26", "K27"]},
    {"code": "A02BC02", "name_en": "Pantoprazole", "name_ar": "بانتوبرازول", "category": "PPI", "avg_cost": 55, "days_supply": 30, "diagnoses": ["K21", "K25"]},
    
    # Mental Health
    {"code": "N06AB06", "name_en": "Sertraline", "name_ar": "سيرترالين", "category": "SSRI", "avg_cost": 85, "days_supply": 30, "diagnoses": ["F32", "F33", "F41"]},
    {"code": "N05BA06", "name_en": "Lorazepam", "name_ar": "لورازيبام", "category": "Benzodiazepine", "avg_cost": 40, "days_supply": 14, "diagnoses": ["F41", "G47"]},
    
    # Antibiotics
    {"code": "J01CA04", "name_en": "Amoxicillin", "name_ar": "أموكسيسيلين", "category": "Antibiotic", "avg_cost": 30, "days_supply": 7, "diagnoses": ["J06", "J18", "J02", "J03"]},
    {"code": "J01FA10", "name_en": "Azithromycin", "name_ar": "أزيثروميسين", "category": "Antibiotic", "avg_cost": 65, "days_supply": 5, "diagnoses": ["J06", "J18", "J20"]},
    
    # Thyroid
    {"code": "H03AA01", "name_en": "Levothyroxine", "name_ar": "ليفوثيروكسين", "category": "Thyroid Hormone", "avg_cost": 35, "days_supply": 30, "diagnoses": ["E03", "E04", "E05"]},
    
    # Vitamins/Supplements
    {"code": "A11CC05", "name_en": "Vitamin D3", "name_ar": "فيتامين د3", "category": "Vitamin", "avg_cost": 25, "days_supply": 30, "diagnoses": ["E55", "M81", "M80"]},
    {"code": "B03AA07", "name_en": "Ferrous Sulfate", "name_ar": "كبريتات الحديدوز", "category": "Iron Supplement", "avg_cost": 20, "days_supply": 30, "diagnoses": ["D50", "D64"]},
]


def generate_pharmacy_claims(n_target: int = 400000) -> pd.DataFrame:
    """Generate synthetic pharmacy claims."""
    
    print("🏥 Generating pharmacy claims...")
    
    # Load patients and claims to get patient info and diagnoses
    patients_path = "data/raw/patients.csv"
    claims_path = "data/raw/claims.csv"
    
    if not os.path.exists(patients_path):
        raise FileNotFoundError(f"Patients file not found: {patients_path}")
    
    patients = pd.read_csv(patients_path)
    print(f"📊 Loaded {len(patients)} patients")
    
    # Get patient diagnoses from claims
    if os.path.exists(claims_path):
        claims = pd.read_csv(claims_path, usecols=['patient_id', 'primary_diagnosis'])
        patient_diagnoses = claims.groupby('patient_id')['primary_diagnosis'].apply(list).to_dict()
        print(f"📊 Loaded diagnoses for {len(patient_diagnoses)} patients")
    else:
        patient_diagnoses = {}
        print("⚠️ No claims file found, generating random medications")
    
    pharmacy_claims = []
    
    # Calculate claims per patient (average ~4 per patient for 400K total)
    avg_claims_per_patient = n_target / len(patients)
    
    for _, patient in tqdm(patients.iterrows(), total=len(patients), desc="Generating pharmacy claims"):
        patient_id = patient['patient_id']
        
        # Get patient's diagnoses
        diagnoses = patient_diagnoses.get(patient_id, [])
        
        # Determine number of pharmacy claims for this patient
        # Chronic patients get more medications
        has_chronic = any(dx in ['E11', 'I10', 'J44', 'J45', 'I25', 'N18'] for dx in diagnoses if isinstance(dx, str))
        
        if has_chronic:
            n_claims = np.random.poisson(lam=6)  # More for chronic patients
        else:
            n_claims = np.random.poisson(lam=3)  # Fewer for others
        
        n_claims = max(1, min(n_claims, 20))  # Between 1 and 20
        
        # Generate claims
        for _ in range(n_claims):
            # Select medication based on diagnoses
            if diagnoses and np.random.random() < 0.7:
                # 70% chance to pick medication matching a diagnosis
                matching_meds = [m for m in MEDICATIONS if any(dx in m['diagnoses'] for dx in diagnoses if isinstance(dx, str))]
                if matching_meds:
                    med = np.random.choice(matching_meds)
                else:
                    med = np.random.choice(MEDICATIONS)
            else:
                med = np.random.choice(MEDICATIONS)
            
            # Generate claim details
            rx_id = f"RX_{uuid.uuid4().hex[:12].upper()}"
            
            # Random date in last 2 years
            days_ago = np.random.randint(0, 730)
            fill_date = datetime.now() - timedelta(days=days_ago)
            
            # Cost with some variation
            cost = max(5, np.random.normal(med['avg_cost'], med['avg_cost'] * 0.2))
            
            # Days supply with variation
            days_supply = max(7, int(np.random.normal(med['days_supply'], 5)))
            
            # Quantity
            quantity = np.random.choice([30, 60, 90, 100, 120])
            
            pharmacy_claims.append({
                'rx_id': rx_id,
                'patient_id': patient_id,
                'medication_code': med['code'],
                'medication_name': med['name_en'],
                'fill_date': fill_date.strftime('%Y-%m-%d'),
                'days_supply': days_supply,
                'quantity': quantity,
                'cost': round(cost, 2),
                'pharmacy_id': f"PH_{np.random.randint(1, 500):04d}",
                'prescriber_id': f"DR_{np.random.randint(1, 1000):05d}",
                'refill_number': np.random.randint(0, 12),
                'generic_flag': int(np.random.random() < 0.7),  # 70% generic
            })
    
    df = pd.DataFrame(pharmacy_claims)
    print(f"✅ Generated {len(df)} pharmacy claims")
    
    return df


def save_pharmacy_claims(df: pd.DataFrame):
    """Save pharmacy claims to CSV."""
    
    output_path = "data/raw/pharmacy_claims.csv"
    df.to_csv(output_path, index=False)
    print(f"💾 Saved to {output_path}")
    
    # Save statistics
    stats = {
        'total_claims': len(df),
        'unique_patients': df['patient_id'].nunique(),
        'unique_medications': df['medication_code'].nunique(),
        'avg_cost': float(df['cost'].mean()),
        'total_cost': float(df['cost'].sum()),
        'avg_days_supply': float(df['days_supply'].mean()),
        'generic_rate': float(df['generic_flag'].mean()),
        'generated_at': datetime.now().isoformat()
    }
    
    stats_path = "outputs/reports/pharmacy_stats.json"
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"📊 Statistics saved to {stats_path}")
    
    return stats


if __name__ == "__main__":
    # Generate pharmacy claims
    df = generate_pharmacy_claims(n_target=400000)
    
    # Save to CSV
    stats = save_pharmacy_claims(df)
    
    print("\n📊 Pharmacy Claims Statistics:")
    print(f"   Total claims: {stats['total_claims']:,}")
    print(f"   Unique patients: {stats['unique_patients']:,}")
    print(f"   Unique medications: {stats['unique_medications']}")
    print(f"   Average cost: {stats['avg_cost']:.2f} SAR")
    print(f"   Total cost: {stats['total_cost']:,.2f} SAR")
    print(f"   Generic rate: {stats['generic_rate']*100:.1f}%")
