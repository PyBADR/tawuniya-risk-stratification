"""
Load diagnoses from JSON into PostgreSQL via docker exec.
"""
import json
import subprocess
import sys

def main():
    # Load JSON
    with open('data/external/diagnoses_catalog.json', 'r', encoding='utf-8') as f:
        diagnoses = json.load(f)
    
    print(f"Loaded {len(diagnoses)} diagnoses from JSON")
    
    # Clear existing and insert new
    sql_commands = ["DELETE FROM diagnoses_catalog;"]
    
    for dx in diagnoses:
        # Escape single quotes in names
        name_en = dx['name_en'].replace("'", "''")
        name_ar = dx['name_ar'].replace("'", "''")
        category = dx['category'].replace("'", "''")
        
        sql = f"""INSERT INTO diagnoses_catalog (icd10_code, name_en, name_ar, category, prevalence_pct) 
                  VALUES ('{dx['icd10']}', '{name_en}', '{name_ar}', '{category}', {dx['prevalence']});"""
        sql_commands.append(sql)
    
    # Join all commands
    full_sql = " ".join(sql_commands)
    
    # Execute via docker
    cmd = [
        'docker', 'exec', '-i', 'tawuniya-postgres',
        'psql', '-U', 'postgres', '-d', 'postgres', '-c', full_sql
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✅ Successfully inserted {len(diagnoses)} diagnoses into database")
    else:
        print(f"❌ Error: {result.stderr}")
        sys.exit(1)
    
    # Verify count
    verify_cmd = [
        'docker', 'exec', '-i', 'tawuniya-postgres',
        'psql', '-U', 'postgres', '-d', 'postgres', '-c', 
        'SELECT COUNT(*) as count FROM diagnoses_catalog;'
    ]
    
    result = subprocess.run(verify_cmd, capture_output=True, text=True)
    print(result.stdout)

if __name__ == '__main__':
    main()
