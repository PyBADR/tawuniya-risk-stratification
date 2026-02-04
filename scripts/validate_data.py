"""
Data Quality Validation Script
==============================

Validates data integrity, distributions, and quality.

Run with: python scripts/validate_data.py
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from sqlalchemy import create_engine, text
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent


class DataValidator:
    """Comprehensive data quality validation"""
    
    def __init__(self):
        self.db_url = os.getenv(
            'DATABASE_URL',
            'postgresql://postgres:password@localhost:5432/postgres'
        )
        self.engine = create_engine(self.db_url)
        self.results = {'checks': [], 'summary': {}}
    
    def run_all(self):
        """Run all validation checks"""
        print("="*60)
        print("🔍 DATA QUALITY VALIDATION")
        print("="*60)
        print()
        
        self.validate_schema()
        self.validate_row_counts()
        self.validate_referential_integrity()
        self.validate_distributions()
        self.validate_missing_values()
        self.validate_outliers()
        self.validate_feature_matrix()
        
        self.print_summary()
        self.save_results()
    
    def add_check(self, name: str, passed: bool, details: str = ""):
        """Add a validation check result"""
        self.results['checks'].append({
            'name': name,
            'passed': passed,
            'details': details
        })
        status = '✅' if passed else '❌'
        print(f"   {status} {name}")
        if details and not passed:
            print(f"      {details}")
    
    def validate_schema(self):
        """Validate database schema"""
        print("🗃️  Validating schema...")
        
        expected_tables = ['patients', 'claims', 'pharmacy_claims', 'lab_results']
        
        with self.engine.connect() as conn:
            result = conn.execute(text("""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'public'
            """))
            existing_tables = [row[0] for row in result]
        
        for table in expected_tables:
            exists = table in existing_tables
            self.add_check(f"Table '{table}' exists", exists)
    
    def validate_row_counts(self):
        """Validate expected row counts"""
        print("\n📊 Validating row counts...")
        
        expected_counts = {
            'patients': 100000,
            'claims': 1000000,
            'pharmacy_claims': 300000,
            'lab_results': 400000
        }
        
        with self.engine.connect() as conn:
            for table, min_count in expected_counts.items():
                try:
                    result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                    count = result.fetchone()[0]
                    passed = count >= min_count
                    self.add_check(
                        f"{table}: {count:,} rows (min: {min_count:,})",
                        passed
                    )
                except Exception as e:
                    self.add_check(f"{table} count", False, str(e))
    
    def validate_referential_integrity(self):
        """Validate foreign key relationships"""
        print("\n🔗 Validating referential integrity...")
        
        checks = [
            ("claims", "patient_id", "patients", "patient_id"),
            ("pharmacy_claims", "patient_id", "patients", "patient_id"),
            ("lab_results", "patient_id", "patients", "patient_id"),
        ]
        
        with self.engine.connect() as conn:
            for child_table, child_col, parent_table, parent_col in checks:
                try:
                    result = conn.execute(text(f"""
                        SELECT COUNT(*) FROM {child_table} c
                        LEFT JOIN {parent_table} p ON c.{child_col} = p.{parent_col}
                        WHERE p.{parent_col} IS NULL
                    """))
                    orphan_count = result.fetchone()[0]
                    passed = orphan_count == 0
                    self.add_check(
                        f"{child_table}.{child_col} -> {parent_table}.{parent_col}",
                        passed,
                        f"{orphan_count} orphan records" if not passed else ""
                    )
                except Exception as e:
                    self.add_check(f"{child_table} FK", False, str(e))
    
    def validate_distributions(self):
        """Validate statistical distributions"""
        print("\n📈 Validating distributions...")
        
        with self.engine.connect() as conn:
            # Age distribution
            try:
                result = conn.execute(text("""
                    SELECT age_group, COUNT(*) as cnt
                    FROM patients
                    GROUP BY age_group
                    ORDER BY age_group
                """))
                age_dist = {row[0]: row[1] for row in result}
                
                # Check if young population (Saudi demographics)
                total = sum(age_dist.values())
                young_pct = sum(v for k, v in age_dist.items() if k in ['0-17', '18-25', '26-35']) / total
                passed = young_pct > 0.4  # At least 40% young
                self.add_check(
                    f"Age distribution (young population: {young_pct:.1%})",
                    passed
                )
            except Exception as e:
                self.add_check("Age distribution", False, str(e))
            
            # Gender distribution
            try:
                result = conn.execute(text("""
                    SELECT gender, COUNT(*) as cnt
                    FROM patients
                    GROUP BY gender
                """))
                gender_dist = {row[0]: row[1] for row in result}
                total = sum(gender_dist.values())
                
                # Check roughly balanced
                for gender, count in gender_dist.items():
                    pct = count / total
                    passed = 0.45 <= pct <= 0.55
                    self.add_check(
                        f"Gender '{gender}': {pct:.1%}",
                        passed
                    )
            except Exception as e:
                self.add_check("Gender distribution", False, str(e))
            
            # Cost distribution (should be log-normal)
            try:
                result = conn.execute(text("""
                    SELECT total_cost FROM claims
                    WHERE total_cost > 0
                    ORDER BY RANDOM()
                    LIMIT 10000
                """))
                costs = [row[0] for row in result]
                
                # Check for positive skew (log-normal characteristic)
                skewness = stats.skew(costs)
                passed = skewness > 1.0  # Positive skew expected
                self.add_check(
                    f"Cost distribution skewness: {skewness:.2f}",
                    passed,
                    "Expected positive skew for healthcare costs"
                )
            except Exception as e:
                self.add_check("Cost distribution", False, str(e))
    
    def validate_missing_values(self):
        """Check for missing values in critical columns"""
        print("\n🔳 Validating missing values...")
        
        critical_columns = [
            ('patients', 'patient_id'),
            ('patients', 'age_group'),
            ('patients', 'gender'),
            ('claims', 'claim_id'),
            ('claims', 'patient_id'),
            ('claims', 'total_cost'),
        ]
        
        with self.engine.connect() as conn:
            for table, column in critical_columns:
                try:
                    result = conn.execute(text(f"""
                        SELECT COUNT(*) FROM {table}
                        WHERE {column} IS NULL
                    """))
                    null_count = result.fetchone()[0]
                    passed = null_count == 0
                    self.add_check(
                        f"{table}.{column} no nulls",
                        passed,
                        f"{null_count} null values" if not passed else ""
                    )
                except Exception as e:
                    self.add_check(f"{table}.{column}", False, str(e))
    
    def validate_outliers(self):
        """Check for extreme outliers"""
        print("\n🚨 Validating outliers...")
        
        with self.engine.connect() as conn:
            # Check for negative costs
            try:
                result = conn.execute(text("""
                    SELECT COUNT(*) FROM claims WHERE total_cost < 0
                """))
                negative_count = result.fetchone()[0]
                passed = negative_count == 0
                self.add_check(
                    "No negative costs",
                    passed,
                    f"{negative_count} negative cost records" if not passed else ""
                )
            except Exception as e:
                self.add_check("Negative costs", False, str(e))
            
            # Check for future dates
            try:
                result = conn.execute(text("""
                    SELECT COUNT(*) FROM claims
                    WHERE claim_date > CURRENT_DATE
                """))
                future_count = result.fetchone()[0]
                passed = future_count == 0
                self.add_check(
                    "No future claim dates",
                    passed,
                    f"{future_count} future dates" if not passed else ""
                )
            except Exception as e:
                self.add_check("Future dates", False, str(e))
    
    def validate_feature_matrix(self):
        """Validate feature matrix file"""
        print("\n📝 Validating feature matrix...")
        
        path = PROJECT_ROOT / 'data' / 'processed' / 'feature_matrix.csv'
        
        if not path.exists():
            self.add_check("Feature matrix exists", False, "File not found")
            return
        
        self.add_check("Feature matrix exists", True)
        
        df = pd.read_csv(path)
        
        # Check shape
        passed = df.shape[0] >= 100000 and df.shape[1] >= 25
        self.add_check(
            f"Feature matrix shape: {df.shape}",
            passed,
            "Expected 100K+ rows, 25+ columns"
        )
        
        # Check for patient_id
        passed = 'patient_id' in df.columns
        self.add_check("patient_id column exists", passed)
        
        # Check for target
        passed = 'high_risk' in df.columns
        self.add_check("high_risk target exists", passed)
        
        if 'high_risk' in df.columns:
            positive_rate = df['high_risk'].mean()
            passed = 0.05 <= positive_rate <= 0.15
            self.add_check(
                f"Target positive rate: {positive_rate:.1%}",
                passed,
                "Expected ~10%"
            )
        
        # Check for missing values
        missing_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
        passed = missing_pct < 0.01  # Less than 1% missing
        self.add_check(
            f"Missing values: {missing_pct:.2%}",
            passed
        )
    
    def print_summary(self):
        """Print validation summary"""
        print()
        print("="*60)
        print("📋 VALIDATION SUMMARY")
        print("="*60)
        
        passed = sum(1 for c in self.results['checks'] if c['passed'])
        total = len(self.results['checks'])
        
        self.results['summary'] = {
            'passed': passed,
            'failed': total - passed,
            'total': total,
            'pass_rate': passed / total if total > 0 else 0
        }
        
        print(f"   ✅ Passed: {passed}")
        print(f"   ❌ Failed: {total - passed}")
        print(f"   📊 Pass Rate: {passed/total:.1%}")
        print("="*60)
    
    def save_results(self):
        """Save validation results"""
        output_path = PROJECT_ROOT / 'outputs' / 'reports' / 'data_validation.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        results = {
            'timestamp': datetime.now().isoformat(),
            **self.results
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved to: {output_path}")


if __name__ == '__main__':
    validator = DataValidator()
    validator.run_all()
