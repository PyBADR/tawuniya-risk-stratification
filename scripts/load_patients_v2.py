"""
Load patients from CSV into PostgreSQL via docker exec.
Matches actual table schema.
"""
import pandas as pd
import subprocess
import sys
from pathlib import Path

def main():
    print("Loading patients into PostgreSQL...")
    
    # Read CSV
    df = pd.read_csv('data/raw/patients.csv')
    print(f"Read {len(df)} patients from CSV")
    
    # Create SQL insert statements matching actual schema
    # Table columns: patient_id, age_group, age_numeric, gender, nationality, region, city, 
    #                enrollment_date, disenrollment_date, policy_type, created_at
    
    sql_lines = []
    
    for _, row in df.iterrows():
        disenroll = f"'{row['disenrollment_date']}'" if pd.notna(row['disenrollment_date']) else 'NULL'
        
        sql = f"""INSERT INTO patients (patient_id, age_group, age_numeric, gender, nationality, region, enrollment_date, disenrollment_date, policy_type) VALUES ('{row['patient_id']}', '{row['age_group']}', {row['age_numeric']}, '{row['gender']}', '{row['nationality']}', '{row['region']}', '{row['enrollment_date']}', {disenroll}, '{row['insurance_plan']}');"""
        sql_lines.append(sql)
    
    # Write to SQL file in batches
    batch_size = 10000
    total_inserted = 0
    
    for i in range(0, len(sql_lines), batch_size):
        batch = sql_lines[i:i+batch_size]
        batch_sql = '\n'.join(batch)
        
        sql_file = f'data/processed/patients_batch_{i}.sql'
        Path(sql_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(sql_file, 'w', encoding='utf-8') as f:
            f.write(batch_sql)
        
        # Copy to container
        subprocess.run([
            'docker', 'cp', sql_file, 'tawuniya-postgres:/tmp/batch.sql'
        ], check=True, capture_output=True)
        
        # Execute
        result = subprocess.run([
            'docker', 'exec', '-i', 'tawuniya-postgres',
            'psql', '-U', 'postgres', '-d', 'postgres', '-f', '/tmp/batch.sql'
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"Error in batch {i}: {result.stderr[:200]}")
        else:
            total_inserted += len(batch)
            print(f"Inserted batch {i//batch_size + 1}: {total_inserted} total")
    
    # Verify
    result = subprocess.run([
        'docker', 'exec', '-i', 'tawuniya-postgres',
        'psql', '-U', 'postgres', '-d', 'postgres', '-c', 
        'SELECT COUNT(*) FROM patients;'
    ], capture_output=True, text=True)
    
    print(result.stdout)
    print(f"✅ Loaded {total_inserted} patients!")

if __name__ == '__main__':
    main()
