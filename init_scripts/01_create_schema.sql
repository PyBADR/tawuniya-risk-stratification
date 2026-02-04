-- Tawuniya Risk Stratification - Database Schema
-- Generated: 2026-02-03

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Diagnoses Catalog
CREATE TABLE IF NOT EXISTS diagnoses_catalog (
    icd10_code VARCHAR(10) PRIMARY KEY,
    name_en VARCHAR(255) NOT NULL,
    name_ar VARCHAR(255),
    category VARCHAR(100),
    prevalence_pct DECIMAL(5,2),
    is_chronic BOOLEAN DEFAULT FALSE,
    charlson_weight INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Medications Catalog
CREATE TABLE IF NOT EXISTS medications_catalog (
    medication_code VARCHAR(20) PRIMARY KEY,
    name_generic VARCHAR(255) NOT NULL,
    name_brand VARCHAR(255),
    atc_code VARCHAR(10),
    drug_class VARCHAR(100),
    is_chronic_medication BOOLEAN DEFAULT FALSE,
    avg_daily_cost DECIMAL(10,2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Providers
CREATE TABLE IF NOT EXISTS providers (
    provider_id VARCHAR(20) PRIMARY KEY,
    name_en VARCHAR(255) NOT NULL,
    name_ar VARCHAR(255),
    provider_type VARCHAR(50) NOT NULL,
    region VARCHAR(100),
    city VARCHAR(100),
    is_network BOOLEAN DEFAULT TRUE,
    tier VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Patients
CREATE TABLE IF NOT EXISTS patients (
    patient_id VARCHAR(20) PRIMARY KEY,
    age_group VARCHAR(10) NOT NULL,
    age_numeric INTEGER,
    gender VARCHAR(10) NOT NULL,
    nationality VARCHAR(20) NOT NULL,
    region VARCHAR(50),
    city VARCHAR(100),
    enrollment_date DATE NOT NULL,
    disenrollment_date DATE,
    policy_type VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_patients_age ON patients(age_group);
CREATE INDEX IF NOT EXISTS idx_patients_gender ON patients(gender);
CREATE INDEX IF NOT EXISTS idx_patients_region ON patients(region);

-- Claims
CREATE TABLE IF NOT EXISTS claims (
    claim_id VARCHAR(30) PRIMARY KEY,
    patient_id VARCHAR(20) NOT NULL REFERENCES patients(patient_id),
    provider_id VARCHAR(20) REFERENCES providers(provider_id),
    claim_date DATE NOT NULL,
    claim_type VARCHAR(30) NOT NULL,
    primary_diagnosis VARCHAR(10) NOT NULL,
    secondary_diagnoses JSONB DEFAULT '[]',
    procedures JSONB DEFAULT '[]',
    total_cost DECIMAL(12,2) NOT NULL CHECK (total_cost >= 0),
    approved_amount DECIMAL(12,2),
    patient_share DECIMAL(12,2) DEFAULT 0,
    claim_status VARCHAR(20) DEFAULT 'APPROVED',
    admission_date DATE,
    discharge_date DATE,
    length_of_stay INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_claims_patient ON claims(patient_id);
CREATE INDEX IF NOT EXISTS idx_claims_date ON claims(claim_date);
CREATE INDEX IF NOT EXISTS idx_claims_diagnosis ON claims(primary_diagnosis);

-- Pharmacy Claims
CREATE TABLE IF NOT EXISTS pharmacy_claims (
    rx_id VARCHAR(30) PRIMARY KEY,
    patient_id VARCHAR(20) NOT NULL REFERENCES patients(patient_id),
    claim_id VARCHAR(30) REFERENCES claims(claim_id),
    fill_date DATE NOT NULL,
    medication_code VARCHAR(20) NOT NULL,
    medication_name VARCHAR(255),
    quantity INTEGER NOT NULL,
    days_supply INTEGER NOT NULL,
    cost DECIMAL(10,2) NOT NULL,
    is_generic BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_pharmacy_patient ON pharmacy_claims(patient_id);
CREATE INDEX IF NOT EXISTS idx_pharmacy_date ON pharmacy_claims(fill_date);

-- Lab Results
CREATE TABLE IF NOT EXISTS lab_results (
    lab_id VARCHAR(30) PRIMARY KEY,
    patient_id VARCHAR(20) NOT NULL REFERENCES patients(patient_id),
    claim_id VARCHAR(30) REFERENCES claims(claim_id),
    test_date DATE NOT NULL,
    test_code VARCHAR(20) NOT NULL,
    test_name VARCHAR(255) NOT NULL,
    result_value DECIMAL(12,4),
    result_unit VARCHAR(50),
    reference_low DECIMAL(12,4),
    reference_high DECIMAL(12,4),
    is_abnormal BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_lab_patient ON lab_results(patient_id);
CREATE INDEX IF NOT EXISTS idx_lab_date ON lab_results(test_date);

-- Patient Features (ML)
CREATE TABLE IF NOT EXISTS patient_features (
    patient_id VARCHAR(20) PRIMARY KEY REFERENCES patients(patient_id),
    feature_date DATE NOT NULL,
    age_numeric INTEGER,
    is_senior BOOLEAN,
    gender_male INTEGER,
    nationality_saudi INTEGER,
    num_claims INTEGER DEFAULT 0,
    total_cost DECIMAL(12,2) DEFAULT 0,
    avg_cost DECIMAL(12,2) DEFAULT 0,
    er_visits INTEGER DEFAULT 0,
    inpatient_stays INTEGER DEFAULT 0,
    has_diabetes INTEGER DEFAULT 0,
    has_hypertension INTEGER DEFAULT 0,
    has_copd INTEGER DEFAULT 0,
    has_asthma INTEGER DEFAULT 0,
    has_heart_disease INTEGER DEFAULT 0,
    chronic_disease_count INTEGER DEFAULT 0,
    charlson_index DECIMAL(5,2) DEFAULT 0,
    num_unique_medications INTEGER DEFAULT 0,
    polypharmacy_flag INTEGER DEFAULT 0,
    medication_adherence_pdc DECIMAL(5,4) DEFAULT 0,
    high_risk INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Risk Scores
CREATE TABLE IF NOT EXISTS risk_scores (
    score_id SERIAL PRIMARY KEY,
    patient_id VARCHAR(20) NOT NULL REFERENCES patients(patient_id),
    model_version VARCHAR(50) NOT NULL,
    score_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    risk_score DECIMAL(5,4) NOT NULL,
    risk_category VARCHAR(20) NOT NULL,
    risk_percentile DECIMAL(5,2),
    top_risk_factors JSONB DEFAULT '[]',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_risk_patient ON risk_scores(patient_id);
CREATE INDEX IF NOT EXISTS idx_risk_category ON risk_scores(risk_category);

-- Audit Log
CREATE TABLE IF NOT EXISTS audit_log (
    log_id SERIAL PRIMARY KEY,
    table_name VARCHAR(100) NOT NULL,
    operation VARCHAR(20) NOT NULL,
    record_id VARCHAR(50),
    user_id VARCHAR(50),
    old_values JSONB,
    new_values JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Sample Data
INSERT INTO diagnoses_catalog (icd10_code, name_en, name_ar, category, prevalence_pct, is_chronic) VALUES
('E11', 'Type 2 Diabetes', 'السكري من النوع الثاني', 'Endocrine', 18.50, TRUE),
('I10', 'Hypertension', 'ارتفاع ضغط الدم', 'Cardiovascular', 15.20, TRUE),
('J45', 'Asthma', 'الربو', 'Respiratory', 8.50, TRUE),
('E66', 'Obesity', 'السمنة', 'Endocrine', 10.20, TRUE),
('J44', 'COPD', 'الانسداد الرئوي', 'Respiratory', 4.80, TRUE)
ON CONFLICT DO NOTHING;

INSERT INTO medications_catalog (medication_code, name_generic, name_brand, atc_code, drug_class, is_chronic_medication) VALUES
('MED001', 'Metformin', 'Glucophage', 'A10BA02', 'Antidiabetic', TRUE),
('MED002', 'Amlodipine', 'Norvasc', 'C08CA01', 'Antihypertensive', TRUE),
('MED003', 'Salbutamol', 'Ventolin', 'R03AC02', 'Bronchodilator', TRUE),
('MED004', 'Atorvastatin', 'Lipitor', 'C10AA05', 'Statin', TRUE),
('MED005', 'Omeprazole', 'Prilosec', 'A02BC01', 'PPI', FALSE)
ON CONFLICT DO NOTHING;

INSERT INTO providers (provider_id, name_en, name_ar, provider_type, region, city, tier) VALUES
('PRV001', 'King Faisal Hospital', 'مستشفى الملك فيصل', 'HOSPITAL', 'Riyadh', 'Riyadh', 'PREMIUM'),
('PRV002', 'Saudi German Hospital', 'المستشفى السعودي الألماني', 'HOSPITAL', 'Makkah', 'Jeddah', 'PREMIUM'),
('PRV003', 'Al Habib Medical', 'مجموعة الحبيب', 'HOSPITAL', 'Riyadh', 'Riyadh', 'STANDARD'),
('PRV004', 'Nahdi Pharmacy', 'صيدلية النهدي', 'PHARMACY', 'Riyadh', 'Riyadh', 'STANDARD'),
('PRV005', 'Al Borg Labs', 'مختبرات البرج', 'LAB', 'Riyadh', 'Riyadh', 'STANDARD')
ON CONFLICT DO NOTHING;

INSERT INTO patients (patient_id, age_group, age_numeric, gender, nationality, region, enrollment_date, policy_type) VALUES
('PT_00000001', '46-55', 52, 'Male', 'Saudi', 'Riyadh', '2023-01-15', 'GOLD'),
('PT_00000002', '36-45', 38, 'Female', 'Saudi', 'Makkah', '2022-06-01', 'SILVER'),
('PT_00000003', '66+', 68, 'Male', 'Saudi', 'Eastern', '2021-03-20', 'PLATINUM'),
('PT_00000004', '26-35', 29, 'Female', 'Non-Saudi', 'Riyadh', '2023-09-10', 'BRONZE'),
('PT_00000005', '56-65', 61, 'Male', 'Saudi', 'Asir', '2022-11-05', 'GOLD')
ON CONFLICT DO NOTHING;

INSERT INTO claims (claim_id, patient_id, provider_id, claim_date, claim_type, primary_diagnosis, total_cost, approved_amount) VALUES
('CLM_0000000001', 'PT_00000001', 'PRV001', '2024-01-15', 'Outpatient', 'E11', 450.00, 450.00),
('CLM_0000000002', 'PT_00000001', 'PRV003', '2024-02-20', 'Outpatient', 'I10', 380.00, 380.00),
('CLM_0000000003', 'PT_00000002', 'PRV002', '2024-01-10', 'Emergency', 'J45', 1200.00, 1100.00),
('CLM_0000000004', 'PT_00000003', 'PRV001', '2024-03-05', 'Inpatient', 'I10', 15000.00, 14500.00),
('CLM_0000000005', 'PT_00000005', 'PRV003', '2024-02-28', 'Outpatient', 'E11', 520.00, 520.00)
ON CONFLICT DO NOTHING;

SELECT 'Schema created successfully' AS status;
