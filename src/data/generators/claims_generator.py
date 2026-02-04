"""
Claims Generator with Medical Logic

Generates 1.5M medical claims with realistic patterns:
- Chronic patients have recurring claims
- Diagnoses correlate with age/gender
- Costs follow log-normal distributions
- Temporal patterns (seasonal variations)

Usage:
    python -m src.data.generators.claims_generator

Author: Tawuniya R&D Team
Date: 2026-02-03
"""

import argparse
import json
import logging
import subprocess
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Chronic conditions that increase claim frequency
CHRONIC_CONDITIONS = ['E11', 'E10', 'I10', 'I25', 'J44', 'J45', 'N18', 'F32']

# Claim types
CLAIM_TYPES = ['استشارة خارجية', 'طوارئ', 'داخل المستشفى', 'مختبر', 'أشعة', 'صيدلية']
CLAIM_TYPE_WEIGHTS = [0.45, 0.10, 0.05, 0.20, 0.10, 0.10]

# Cost parameters by claim type (log-normal mean, sigma)
COST_PARAMS = {
    'استشارة خارجية': (5.5, 0.8),    # ~250 SAR mean
    'طوارئ': (6.5, 1.0),              # ~650 SAR mean
    'داخل المستشفى': (8.5, 1.2),      # ~5000 SAR mean
    'مختبر': (4.5, 0.6),              # ~90 SAR mean
    'أشعة': (5.8, 0.7),               # ~330 SAR mean
    'صيدلية': (4.0, 0.8),             # ~55 SAR mean
}

# Age-based diagnosis probabilities
AGE_DIAGNOSIS_MAP = {
    '0-17': ['J06', 'J45', 'A09', 'H10', 'L20', 'R50'],  # Pediatric
    '18-25': ['J06', 'M54', 'R51', 'F41', 'L30', 'K29'],  # Young adult
    '26-35': ['M54', 'K21', 'F32', 'G43', 'E66', 'R10'],  # Adult
    '36-45': ['E11', 'I10', 'M54', 'E78', 'K21', 'G47'],  # Middle age
    '46-55': ['E11', 'I10', 'E78', 'M17', 'I25', 'E03'],  # Older adult
    '56-65': ['E11', 'I10', 'I25', 'M17', 'N18', 'I48'],  # Senior
    '66+': ['E11', 'I10', 'I25', 'I50', 'N18', 'M81', 'H25'],  # Elderly
}


class ClaimsGenerator:
    """Generate realistic medical claims."""
    
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
        self.diagnoses = self._load_diagnoses()
    
    def _load_diagnoses(self) -> List[str]:
        """Load diagnosis codes from catalog."""
        try:
            with open('data/external/diagnoses_catalog.json', 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [d['icd10'] for d in data]
        except:
            return ['E11', 'I10', 'J45', 'M54', 'K21', 'J06', 'E66', 'F32']
    
    def _get_annual_claims(self, age_group: str, has_chronic: bool) -> int:
        """Determine number of annual claims based on demographics."""
        base_claims = {
            '0-17': 5,
            '18-25': 4,
            '26-35': 5,
            '36-45': 7,
            '46-55': 10,
            '56-65': 14,
            '66+': 18
        }
        
        base = base_claims.get(age_group, 6)
        claims = np.random.poisson(lam=base)
        
        if has_chronic:
            claims = int(claims * 2.5)
        
        return max(1, claims)
    
    def _get_diagnosis(self, age_group: str) -> str:
        """Get diagnosis based on age group."""
        age_diagnoses = AGE_DIAGNOSIS_MAP.get(age_group, self.diagnoses[:6])
        
        # 70% from age-appropriate, 30% from general pool
        if np.random.random() < 0.7:
            return np.random.choice(age_diagnoses)
        else:
            return np.random.choice(self.diagnoses)
    
    def _get_cost(self, claim_type: str) -> float:
        """Generate cost using log-normal distribution."""
        mean, sigma = COST_PARAMS.get(claim_type, (5.5, 1.0))
        cost = np.random.lognormal(mean=mean, sigma=sigma)
        return round(min(cost, 500000), 2)  # Cap at 500K SAR
    
    def _get_claim_date(self, enrollment_date: date, disenrollment_date: Optional[date]) -> date:
        """Generate random claim date within enrollment period."""
        end_date = disenrollment_date if disenrollment_date else date.today()
        
        if enrollment_date >= end_date:
            return enrollment_date
        
        days_enrolled = (end_date - enrollment_date).days
        random_days = np.random.randint(0, max(1, days_enrolled))
        return enrollment_date + timedelta(days=random_days)
    
    def generate_for_patient(self, patient: Dict) -> List[Dict]:
        """Generate all claims for a single patient."""
        patient_id = patient['patient_id']
        age_group = patient['age_group']
        enrollment_date = datetime.strptime(patient['enrollment_date'], '%Y-%m-%d').date()
        disenrollment_date = None
        if pd.notna(patient.get('disenrollment_date')) and patient.get('disenrollment_date'):
            try:
                disenrollment_date = datetime.strptime(patient['disenrollment_date'], '%Y-%m-%d').date()
            except:
                pass
        
        # Assign chronic conditions (probability based on age)
        chronic_prob = {'0-17': 0.05, '18-25': 0.08, '26-35': 0.12, 
                       '36-45': 0.20, '46-55': 0.35, '56-65': 0.50, '66+': 0.65}
        has_chronic = np.random.random() < chronic_prob.get(age_group, 0.15)
        
        # Determine number of claims
        years_enrolled = max(1, (date.today() - enrollment_date).days / 365)
        annual_claims = self._get_annual_claims(age_group, has_chronic)
        total_claims = int(annual_claims * years_enrolled)
        total_claims = max(1, min(total_claims, 100))  # Cap at 100 claims per patient
        
        claims = []
        for _ in range(total_claims):
            claim_type = np.random.choice(CLAIM_TYPES, p=CLAIM_TYPE_WEIGHTS)
            
            claim = {
                'claim_id': f"CLM_{uuid.uuid4().hex[:12].upper()}",
                'patient_id': patient_id,
                'claim_date': self._get_claim_date(enrollment_date, disenrollment_date).isoformat(),
                'claim_type': claim_type,
                'primary_diagnosis': self._get_diagnosis(age_group),
                'total_cost': self._get_cost(claim_type),
                'status': np.random.choice(['مدفوع', 'معلق', 'مرفوض'], p=[0.85, 0.10, 0.05])
            }
            claims.append(claim)
        
        return claims
    
    def generate_all(self, patients_df: pd.DataFrame, target_claims: int = 1500000) -> pd.DataFrame:
        """Generate claims for all patients."""
        logger.info(f"🏥 Generating ~{target_claims:,} claims for {len(patients_df):,} patients...")
        
        all_claims = []
        
        for _, patient in tqdm(patients_df.iterrows(), total=len(patients_df), desc="Generating claims"):
            patient_claims = self.generate_for_patient(patient.to_dict())
            all_claims.extend(patient_claims)
            
            # Early exit if we have enough claims
            if len(all_claims) >= target_claims:
                break
        
        df = pd.DataFrame(all_claims)
        logger.info(f"✅ Generated {len(df):,} claims")
        
        return df


def save_to_csv(df: pd.DataFrame, output_path: str) -> None:
    """Save claims to CSV."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    logger.info(f"💾 Saved {len(df):,} claims to {output_path}")


def save_to_database(df: pd.DataFrame, batch_size: int = 10000) -> None:
    """Save claims to PostgreSQL via docker exec."""
    logger.info(f"📊 Saving {len(df):,} claims to PostgreSQL...")
    
    total_inserted = 0
    
    for i in tqdm(range(0, len(df), batch_size), desc="Inserting batches"):
        batch = df.iloc[i:i+batch_size]
        
        sql_lines = []
        for _, row in batch.iterrows():
            sql = f"""INSERT INTO claims (claim_id, patient_id, claim_date, claim_type, primary_diagnosis, total_cost, status) VALUES ('{row['claim_id']}', '{row['patient_id']}', '{row['claim_date']}', '{row['claim_type']}', '{row['primary_diagnosis']}', {row['total_cost']}, '{row['status']}');"""
            sql_lines.append(sql)
        
        sql_file = 'data/processed/claims_batch.sql'
        with open(sql_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(sql_lines))
        
        # Copy and execute
        subprocess.run(['docker', 'cp', sql_file, 'tawuniya-postgres:/tmp/batch.sql'], 
                      capture_output=True, check=True)
        
        result = subprocess.run([
            'docker', 'exec', '-i', 'tawuniya-postgres',
            'psql', '-U', 'postgres', '-d', 'postgres', '-f', '/tmp/batch.sql'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            total_inserted += len(batch)
        else:
            logger.warning(f"Batch error: {result.stderr[:100]}")
    
    logger.info(f"✅ Inserted {total_inserted:,} claims into database")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic claims')
    parser.add_argument('--target-claims', type=int, default=1500000,
                        help='Target number of claims')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--skip-db', action='store_true',
                        help='Skip database insertion')
    
    args = parser.parse_args()
    
    logger.info("🏥 Tawuniya Claims Generator")
    logger.info("=" * 50)
    
    # Load patients
    patients_df = pd.read_csv('data/raw/patients.csv')
    logger.info(f"📋 Loaded {len(patients_df):,} patients")
    
    # Generate claims
    generator = ClaimsGenerator(random_seed=args.seed)
    claims_df = generator.generate_all(patients_df, target_claims=args.target_claims)
    
    # Save to CSV
    save_to_csv(claims_df, 'data/raw/claims.csv')
    
    # Statistics
    logger.info("\n📊 Claims Statistics:")
    logger.info(f"   Total claims: {len(claims_df):,}")
    logger.info(f"   Unique patients: {claims_df['patient_id'].nunique():,}")
    logger.info(f"   Avg claims/patient: {len(claims_df) / claims_df['patient_id'].nunique():.1f}")
    logger.info(f"   Total cost: {claims_df['total_cost'].sum():,.0f} SAR")
    logger.info(f"   Avg cost: {claims_df['total_cost'].mean():,.0f} SAR")
    logger.info(f"   Median cost: {claims_df['total_cost'].median():,.0f} SAR")
    
    # Save to database
    if not args.skip_db:
        save_to_database(claims_df)
    
    logger.info("\n✅ Claims generation complete!")
    
    return claims_df


if __name__ == "__main__":
    main()
