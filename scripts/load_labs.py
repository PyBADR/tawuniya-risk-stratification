"""Load lab results into PostgreSQL."""

import pandas as pd
import psycopg2
from tqdm import tqdm

# Database connection
conn = psycopg2.connect(
    host="localhost",
    port=5432,
    database="postgres",
    user="postgres",
    password="password"
)
conn.autocommit = False
cur = conn.cursor()

print("Loading lab results into PostgreSQL...")

# Read CSV
df = pd.read_csv("data/raw/lab_results.csv")
print(f"Read {len(df):,} lab results from CSV")

# Get valid patient IDs
cur.execute("SELECT patient_id FROM patients")
valid_patients = set(row[0] for row in cur.fetchall())
print(f"Found {len(valid_patients):,} valid patients in database")

# Filter to valid patients
df = df[df['patient_id'].isin(valid_patients)]
print(f"Filtered to {len(df):,} results with valid patient IDs")

# Insert in batches
batch_size = 5000
total_batches = (len(df) + batch_size - 1) // batch_size

for i in tqdm(range(0, len(df), batch_size), total=total_batches, desc="Inserting batches"):
    batch = df.iloc[i:i+batch_size]
    
    values = []
    for _, row in batch.iterrows():
        values.append(f"""(
            '{row['result_id']}',
            '{row['patient_id']}',
            '{row['test_code']}',
            '{row['test_name']}',
            {row['result_value']},
            '{row['unit']}',
            {row['reference_low']},
            {row['reference_high']},
            {row['is_abnormal']},
            '{row['result_date']}',
            '{row['ordering_provider']}',
            '{row['facility_id']}'
        )""")
    
    sql = f"""
    INSERT INTO lab_results (
        result_id, patient_id, test_code, test_name,
        result_value, unit, reference_low, reference_high,
        is_abnormal, result_date, ordering_provider, facility_id
    ) VALUES {','.join(values)}
    ON CONFLICT (result_id) DO NOTHING
    """
    
    try:
        cur.execute(sql)
        conn.commit()
    except Exception as e:
        print(f"Error in batch {i//batch_size}: {e}")
        conn.rollback()

# Verify count
cur.execute("SELECT COUNT(*) FROM lab_results")
count = cur.fetchone()[0]
print(f"\n\u2705 Loaded {count:,} lab results!")

cur.close()
conn.close()
