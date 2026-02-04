"""
Load claims from CSV into PostgreSQL via docker exec.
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
    
    batch_size = 10000
    total_inserted = 0
    
    for i in tqdm(range(0, len(df), batch_size), desc="Inserting batches"):
        batch = df.iloc[i:i+batch_size]
        
        sql_lines = []
        for _, row in batch.iterrows():
            sql = f"""INSERT INTO claims (claim_id, patient_id, claim_date, claim_type, primary_diagnosis, total_cost, status) VALUES ('{row['claim_id']}', '{row['patient_id']}', '{row['claim_date']}', '{row['claim_type']}', '{row['primary_diagnosis']}', {row['total_cost']}, '{row['status']}');"""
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
            print(f"Batch {i} error: {result.stderr[:100]}")
    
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
