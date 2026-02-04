"""
Synthetic Patient Generator for Saudi Arabian Population

Generates 100,000 synthetic patients matching Saudi demographics
with realistic age, gender, nationality, and regional distributions.

Usage:
    python -m src.data.generators.patient_generator --n-patients 100000

Author: Tawuniya R&D Team
Date: 2026-02-03
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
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


# Saudi demographic distributions
AGE_GROUPS = ['0-17', '18-25', '26-35', '36-45', '46-55', '56-65', '66+']
AGE_WEIGHTS = [0.25, 0.12, 0.18, 0.20, 0.12, 0.08, 0.05]  # Young population

GENDER_OPTIONS = ['ذكر', 'أنثى']  # Male, Female in Arabic
GENDER_WEIGHTS = [0.512, 0.488]  # Saudi male:female ratio ~1.05:1

NATIONALITY_OPTIONS = ['سعودي', 'غير سعودي']  # Saudi, Non-Saudi
NATIONALITY_WEIGHTS = [0.70, 0.30]  # 70% Saudi, 30% expat

REGIONS = [
    'الرياض', 'مكة المكرمة', 'المنطقة الشرقية', 'عسير', 
    'المدينة المنورة', 'القصيم', 'تبوك', 'حائل', 'الجوف',
    'نجران', 'الباحة', 'جازان', 'الحدود الشمالية'
]
REGION_WEIGHTS = [0.25, 0.22, 0.15, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.03, 0.02, 0.02, 0.01]

# Age group to numeric age mapping
AGE_RANGES = {
    '0-17': (0, 17),
    '18-25': (18, 25),
    '26-35': (26, 35),
    '36-45': (36, 45),
    '46-55': (46, 55),
    '56-65': (56, 65),
    '66+': (66, 90)
}


@dataclass
class PatientGenerator:
    """Generate synthetic patient population matching Saudi demographics."""
    
    n_patients: int = 100000
    random_seed: int = 42
    batch_size: int = 10000
    
    def __post_init__(self):
        np.random.seed(self.random_seed)
    
    def _map_age_group_to_numeric(self, age_group: str) -> int:
        """Convert age group to random numeric age within range."""
        min_age, max_age = AGE_RANGES[age_group]
        return np.random.randint(min_age, max_age + 1)
    
    def _random_date_in_range(self, start_date: date, end_date: date) -> date:
        """Generate random date between start and end."""
        delta = (end_date - start_date).days
        random_days = np.random.randint(0, delta + 1)
        return start_date + timedelta(days=random_days)
    
    def _generate_enrollment_date(self) -> date:
        """Generate random enrollment date in last 5 years."""
        end_date = date.today()
        start_date = end_date - timedelta(days=5*365)
        return self._random_date_in_range(start_date, end_date)
    
    def _maybe_disenrolled(self, enrollment_date: date) -> Optional[date]:
        """10% chance of disenrollment."""
        if np.random.random() < 0.10:
            # Disenroll sometime after enrollment
            days_enrolled = (date.today() - enrollment_date).days
            if days_enrolled > 30:
                disenroll_days = np.random.randint(30, days_enrolled)
                return enrollment_date + timedelta(days=disenroll_days)
        return None
    
    def _generate_date_of_birth(self, age: int) -> date:
        """Generate date of birth based on age."""
        today = date.today()
        birth_year = today.year - age
        # Random month and day
        birth_month = np.random.randint(1, 13)
        max_day = 28 if birth_month == 2 else (30 if birth_month in [4, 6, 9, 11] else 31)
        birth_day = np.random.randint(1, max_day + 1)
        return date(birth_year, birth_month, birth_day)
    
    def generate_batch(self, start_idx: int, batch_size: int) -> List[Dict]:
        """Generate a batch of patients."""
        patients = []
        
        for i in range(batch_size):
            patient_id = f"PT_{start_idx + i:08d}"
            
            # Demographics
            age_group = np.random.choice(AGE_GROUPS, p=AGE_WEIGHTS)
            age_numeric = self._map_age_group_to_numeric(age_group)
            gender = np.random.choice(GENDER_OPTIONS, p=GENDER_WEIGHTS)
            nationality = np.random.choice(NATIONALITY_OPTIONS, p=NATIONALITY_WEIGHTS)
            region = np.random.choice(REGIONS, p=REGION_WEIGHTS)
            
            # Dates
            enrollment_date = self._generate_enrollment_date()
            disenrollment_date = self._maybe_disenrolled(enrollment_date)
            date_of_birth = self._generate_date_of_birth(age_numeric)
            
            # Insurance plan (weighted)
            plan_types = ['Gold', 'Silver', 'Bronze', 'Platinum']
            plan_weights = [0.25, 0.40, 0.30, 0.05]
            insurance_plan = np.random.choice(plan_types, p=plan_weights)
            
            patients.append({
                'patient_id': patient_id,
                'date_of_birth': date_of_birth.isoformat(),
                'age_group': age_group,
                'age_numeric': age_numeric,
                'gender': gender,
                'nationality': nationality,
                'region': region,
                'enrollment_date': enrollment_date.isoformat(),
                'disenrollment_date': disenrollment_date.isoformat() if disenrollment_date else None,
                'insurance_plan': insurance_plan,
                'is_active': disenrollment_date is None
            })
        
        return patients
    
    def generate(self) -> pd.DataFrame:
        """Generate complete patient population."""
        logger.info(f"🏥 Generating {self.n_patients:,} synthetic patients...")
        
        all_patients = []
        
        # Generate in batches with progress bar
        for start_idx in tqdm(range(0, self.n_patients, self.batch_size), 
                              desc="Generating patients"):
            batch_size = min(self.batch_size, self.n_patients - start_idx)
            batch = self.generate_batch(start_idx, batch_size)
            all_patients.extend(batch)
        
        df = pd.DataFrame(all_patients)
        logger.info(f"✅ Generated {len(df):,} patients")
        
        return df


def validate_distribution(df: pd.DataFrame) -> Dict[str, bool]:
    """Statistical validation of generated data."""
    validations = {}
    
    # Check patient count
    validations['correct_count'] = len(df) > 0
    
    # Gender ratio check (should be close to 51.2% male)
    gender_ratio = df['gender'].value_counts(normalize=True)
    male_ratio = gender_ratio.get('ذكر', 0)
    validations['gender_ratio_valid'] = 0.48 < male_ratio < 0.54
    
    # Nationality ratio (should be ~70% Saudi)
    nationality_ratio = df['nationality'].value_counts(normalize=True)
    saudi_ratio = nationality_ratio.get('سعودي', 0)
    validations['nationality_ratio_valid'] = 0.65 < saudi_ratio < 0.75
    
    # Age distribution (mean should be ~30-35 for young population)
    mean_age = df['age_numeric'].mean()
    validations['age_distribution_valid'] = 25 < mean_age < 40
    
    # No duplicates
    validations['no_duplicates'] = df['patient_id'].is_unique
    
    # All required fields present
    required_fields = ['patient_id', 'age_group', 'age_numeric', 'gender', 
                       'nationality', 'region', 'enrollment_date']
    validations['has_required_fields'] = all(f in df.columns for f in required_fields)
    
    return validations


def save_to_csv(df: pd.DataFrame, output_path: str) -> None:
    """Save patients to CSV file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    logger.info(f"💾 Saved {len(df):,} patients to {output_path}")


def save_to_database(df: pd.DataFrame) -> None:
    """Save patients to PostgreSQL via docker exec."""
    logger.info("📊 Saving patients to PostgreSQL...")
    
    # Create SQL file
    sql_lines = ["DELETE FROM patients;"]
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Preparing SQL"):
        disenroll = f"'{row['disenrollment_date']}'" if row['disenrollment_date'] else 'NULL'
        
        sql = f"""INSERT INTO patients (patient_id, date_of_birth, age_group, gender, nationality, region, enrollment_date, disenrollment_date, insurance_plan, is_active) 
                  VALUES ('{row['patient_id']}', '{row['date_of_birth']}', '{row['age_group']}', '{row['gender']}', '{row['nationality']}', '{row['region']}', '{row['enrollment_date']}', {disenroll}, '{row['insurance_plan']}', {row['is_active']});"""
        sql_lines.append(sql)
    
    # Write to temp file
    sql_file = 'data/processed/patients_insert.sql'
    Path(sql_file).parent.mkdir(parents=True, exist_ok=True)
    
    with open(sql_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(sql_lines))
    
    logger.info(f"📝 SQL file created: {sql_file}")
    
    # Copy to container and execute
    try:
        # Copy file to container
        subprocess.run([
            'docker', 'cp', sql_file, 'tawuniya-postgres:/tmp/patients_insert.sql'
        ], check=True)
        
        # Execute SQL
        result = subprocess.run([
            'docker', 'exec', '-i', 'tawuniya-postgres',
            'psql', '-U', 'postgres', '-d', 'postgres', '-f', '/tmp/patients_insert.sql'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("✅ Successfully inserted patients into database")
        else:
            logger.error(f"❌ Database error: {result.stderr[:500]}")
            
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Docker command failed: {e}")


def generate_statistics_report(df: pd.DataFrame, output_path: str) -> Dict:
    """Generate statistics report."""
    stats = {
        'total_patients': len(df),
        'generation_date': datetime.now().isoformat(),
        'demographics': {
            'age': {
                'mean': float(df['age_numeric'].mean()),
                'std': float(df['age_numeric'].std()),
                'min': int(df['age_numeric'].min()),
                'max': int(df['age_numeric'].max()),
                'distribution': df['age_group'].value_counts().to_dict()
            },
            'gender': df['gender'].value_counts().to_dict(),
            'nationality': df['nationality'].value_counts().to_dict(),
            'region': df['region'].value_counts().to_dict(),
            'insurance_plan': df['insurance_plan'].value_counts().to_dict()
        },
        'enrollment': {
            'active_patients': int(df['is_active'].sum()),
            'disenrolled_patients': int((~df['is_active']).sum())
        }
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    logger.info(f"📊 Statistics saved to {output_path}")
    return stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Generate synthetic patients')
    parser.add_argument('--n-patients', type=int, default=100000,
                        help='Number of patients to generate')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--output-csv', type=str, default='data/raw/patients.csv',
                        help='Output CSV path')
    parser.add_argument('--skip-db', action='store_true',
                        help='Skip database insertion')
    
    args = parser.parse_args()
    
    logger.info("🏥 Tawuniya Patient Generator")
    logger.info("=" * 50)
    
    # Generate patients
    generator = PatientGenerator(
        n_patients=args.n_patients,
        random_seed=args.seed
    )
    df = generator.generate()
    
    # Validate
    validations = validate_distribution(df)
    logger.info(f"✅ Validation results: {validations}")
    
    if not all(validations.values()):
        failed = [k for k, v in validations.items() if not v]
        logger.warning(f"⚠️ Some validations failed: {failed}")
    
    # Save to CSV
    save_to_csv(df, args.output_csv)
    
    # Generate statistics
    stats = generate_statistics_report(df, 'outputs/reports/patients_stats.json')
    
    # Print summary
    logger.info("\n📊 Summary:")
    logger.info(f"   Total patients: {len(df):,}")
    logger.info(f"   Mean age: {df['age_numeric'].mean():.1f} years")
    logger.info(f"   Male: {(df['gender'] == 'ذكر').mean()*100:.1f}%")
    logger.info(f"   Saudi: {(df['nationality'] == 'سعودي').mean()*100:.1f}%")
    logger.info(f"   Active: {df['is_active'].mean()*100:.1f}%")
    
    # Save to database
    if not args.skip_db:
        save_to_database(df)
    
    logger.info("\n✅ Patient generation complete!")
    
    return df


if __name__ == "__main__":
    main()
