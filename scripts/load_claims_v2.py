"""
Load claims from CSV into PostgreSQL - handles foreign keys properly.
"""
import pandas as pd
import subprocess
import sys
from pathlib import Path
from tqdm import tqdm

def main():
    print("Loading claims into PostgreSQL...")
    
    # Read CSV
    df = pd.read_csv('data/raw/claims.csv')
    print(f"Read {len(df):,} claims from CSV")
    
    # Get valid patient IDs from database
    result = subprocess.run([
        'docker', 'exec', '-i', 'tawuniya-postgres',
        'psql', '-U', 'postgres', '-d', 'postgres', '-t', '-c',
        'SELECT patient_id FROM patients;'
    ], capture_output=True, text=True)
    
    valid_patients = set(p.strip() for p in result.stdout.strip().split('\n') if p.strip())
    print(f"Found {len(valid_patients):,} valid patients in database")
    
    # Filter claims to only valid patients
    df = df[df['patient_id'].isin(valid_patients)]
    print(f"Filtered to {len(df):,} claims with valid patient IDs")
    
    # First, add some providers
    provider_sql = """
    INSERT INTO providers (provider_id, name_en, name_ar, provider_type, city, region) VALUES
    ('PRV_001', 'King Faisal Hospital', 'مستشفى الملك فيصل', 'Hospital', 'Riyadh', 'الرياض'),
    ('PRV_002', 'Saudi German Hospital', 'المستشفى السعودي الألماني', 'Hospital', 'Jeddah', 'مكة المكرمة'),
    ('PRV_003', 'Dr. Sulaiman Al Habib', 'مستشفى الدكتور سليمان الحبيب', 'Hospital', 'Riyadh', 'الرياض'),
    ('PRV_004', 'Al Mouwasat Hospital', 'مستشفى المواساة', 'Hospital', 'Dammam', 'المنطقة الشرقية'),
    ('PRV_005', 'Primary Care Clinic', 'عيادة الرعاية الأولية', 'Clinic', 'Riyadh', 'الرياض')
    ON CONFLICT (provider_id) DO NOTHING;
    """
    
    # Write and execute provider SQL
    with open('data/processed/providers.sql', 'w', encoding='utf-8') as f:
        f.write(provider_sql)
    
    subprocess.run(['docker', 'cp', 'data/processed/providers.sql', 'tawuniya-postgres:/tmp/providers.sql'], check=True)
    subprocess.run([
        'docker', 'exec', '-i', 'tawuniya-postgres',
        'psql', '-U', 'postgres', '-d', 'postgres', '-f', '/tmp/providers.sql'
    ], capture_output=True)
    print("Added providers")
    
    # Provider IDs to randomly assign
    providers = ['PRV_001', 'PRV_002', 'PRV_003', 'PRV_004', 'PRV_005']
    
    batch_size = 5000
    total_inserted = 0
    
    for i in tqdm(range(0, len(df), batch_size), desc="Inserting batches"):
        batch = df.iloc[i:i+batch_size]
        
        sql_lines = []
        for idx, row in batch.iterrows():
            # Assign random provider
            provider_id = providers[idx % len(providers)]
            
            # Handle claim_type mapping to match schema
            claim_type = row['claim_type']
            
            sql = f"""INSERT INTO claims (claim_id, patient_id, provider_id, claim_date, claim_type, primary_diagnosis, total_cost, claim_status) VALUES ('{row['claim_id']}', '{row['patient_id']}', '{provider_id}', '{row['claim_date']}', '{claim_type}', '{row['primary_diagnosis']}', {row['total_cost']}, '{row['status']}') ON CONFLICT (claim_id) DO NOTHING;"""
            sql_lines.append(sql)
        
        sql_file = 'data/processed/claims_batch.sql'
        Path(sql_file).parent.mkdir(parents=True, exist_ok=True)
        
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
            # Print first error for debugging
            if 'ERROR' in result.stderr:
                print(f"\nBatch {i} error: {result.stderr[:300]}")
                break
    
    # Verify
    result = subprocess.run([
        'docker', 'exec', '-i', 'tawuniya-postgres',
        'psql', '-U', 'postgres', '-d', 'postgres', '-c', 
        'SELECT COUNT(*) FROM claims;'
    ], capture_output=True, text=True)
    
    print(result.stdout)
    print(f"✅ Loaded {total_inserted:,} claims!")

if __name__ == '__main__':
    main()
