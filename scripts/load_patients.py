"""
Load patients from CSV into PostgreSQL via docker exec.
Uses COPY command for fast bulk loading.
"""
import subprocess
import sys

def main():
    print("Loading patients into PostgreSQL...")
    
    # Copy CSV to container
    result = subprocess.run([
        'docker', 'cp', 
        'data/raw/patients.csv', 
        'tawuniya-postgres:/tmp/patients.csv'
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error copying file: {result.stderr}")
        sys.exit(1)
    
    print("CSV copied to container")
    
    # Create temp table and load
    sql = """
    DELETE FROM patients;
    
    CREATE TEMP TABLE patients_temp (
        patient_id VARCHAR(20),
        date_of_birth DATE,
        age_group VARCHAR(10),
        age_numeric INTEGER,
        gender VARCHAR(20),
        nationality VARCHAR(20),
        region VARCHAR(50),
        enrollment_date DATE,
        disenrollment_date DATE,
        insurance_plan VARCHAR(20),
        is_active BOOLEAN
    );
    
    \\COPY patients_temp FROM '/tmp/patients.csv' WITH (FORMAT csv, HEADER true);
    
    INSERT INTO patients (patient_id, date_of_birth, age_group, gender, nationality, region, enrollment_date, disenrollment_date, insurance_plan, is_active)
    SELECT patient_id, date_of_birth, age_group, gender, nationality, region, enrollment_date, disenrollment_date, insurance_plan, is_active
    FROM patients_temp;
    
    SELECT COUNT(*) as loaded_count FROM patients;
    """
    
    # Write SQL to file
    with open('data/processed/load_patients.sql', 'w') as f:
        f.write(sql)
    
    # Copy SQL to container
    subprocess.run([
        'docker', 'cp',
        'data/processed/load_patients.sql',
        'tawuniya-postgres:/tmp/load_patients.sql'
    ], check=True)
    
    # Execute
    result = subprocess.run([
        'docker', 'exec', '-i', 'tawuniya-postgres',
        'psql', '-U', 'postgres', '-d', 'postgres', '-f', '/tmp/load_patients.sql'
    ], capture_output=True, text=True)
    
    print(result.stdout)
    if result.stderr:
        print(f"Errors: {result.stderr[:500]}")
    
    if result.returncode == 0:
        print("✅ Patients loaded successfully!")
    else:
        print("❌ Load failed")

if __name__ == '__main__':
    main()
