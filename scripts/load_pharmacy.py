"""Load pharmacy claims into PostgreSQL."""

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

print("Loading pharmacy claims into PostgreSQL...")

# Read CSV
df = pd.read_csv("data/raw/pharmacy_claims.csv")
print(f"Read {len(df):,} pharmacy claims from CSV")

# Get valid patient IDs
cur.execute("SELECT patient_id FROM patients")
valid_patients = set(row[0] for row in cur.fetchall())
print(f"Found {len(valid_patients):,} valid patients in database")

# Filter to valid patients
df = df[df['patient_id'].isin(valid_patients)]
print(f"Filtered to {len(df):,} claims with valid patient IDs")

# Insert in batches
batch_size = 5000
total_batches = (len(df) + batch_size - 1) // batch_size

for i in tqdm(range(0, len(df), batch_size), total=total_batches, desc="Inserting batches"):
    batch = df.iloc[i:i+batch_size]
    
    values = []
    for _, row in batch.iterrows():
        values.append(f"""(
            '{row['rx_id']}',
            '{row['patient_id']}',
            '{row['medication_code']}',
            '{row['medication_name']}',
            '{row['fill_date']}',
            {row['days_supply']},
            {row['quantity']},
            {row['cost']},
            '{row['pharmacy_id']}',
            '{row['prescriber_id']}',
            {row['refill_number']},
            {row['generic_flag']}
        )""")
    
    sql = f"""
    INSERT INTO pharmacy_claims (
        rx_id, patient_id, medication_code, medication_name,
        fill_date, days_supply, quantity, cost,
        pharmacy_id, prescriber_id, refill_number, generic_flag
    ) VALUES {','.join(values)}
    ON CONFLICT (rx_id) DO NOTHING
    """
    
    try:
        cur.execute(sql)
        conn.commit()
    except Exception as e:
        print(f"Error in batch {i//batch_size}: {e}")
        conn.rollback()

# Verify count
cur.execute("SELECT COUNT(*) FROM pharmacy_claims")
count = cur.fetchone()[0]
print(f"\n✅ Loaded {count:,} pharmacy claims!")

cur.close()
conn.close()
