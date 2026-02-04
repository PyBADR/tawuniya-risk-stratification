"""
Ollama-Powered Diagnosis Generator for Saudi Arabian Medical Data

This module generates realistic Saudi Arabian medical diagnoses with ICD-10 codes
using Ollama LLM, with a fallback to predefined data if Ollama is unavailable.

Usage:
    python -m src.data.generators.diagnosis_generator

Author: Tawuniya R&D Team
Date: 2026-02-03
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import requests
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Ollama configuration
OLLAMA_HOST = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'llama2')

# Database configuration
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql://postgres:password@localhost:5432/postgres'
)

# Fallback diagnoses if Ollama fails
FALLBACK_DIAGNOSES: List[Dict] = [
    {"icd10": "E11", "name_en": "Type 2 Diabetes Mellitus", "name_ar": "السكري من النوع الثاني", "prevalence": 18.5, "category": "Endocrine"},
    {"icd10": "I10", "name_en": "Essential Hypertension", "name_ar": "ارتفاع ضغط الدم الأساسي", "prevalence": 15.2, "category": "Cardiovascular"},
    {"icd10": "E66", "name_en": "Obesity", "name_ar": "السمنة", "prevalence": 10.8, "category": "Endocrine"},
    {"icd10": "J45", "name_en": "Asthma", "name_ar": "الربو", "prevalence": 8.5, "category": "Respiratory"},
    {"icd10": "J44", "name_en": "Chronic Obstructive Pulmonary Disease", "name_ar": "مرض الانسداد الرئوي المزمن", "prevalence": 4.2, "category": "Respiratory"},
    {"icd10": "E78", "name_en": "Dyslipidemia", "name_ar": "اضطراب شحوم الدم", "prevalence": 7.8, "category": "Endocrine"},
    {"icd10": "I25", "name_en": "Chronic Ischemic Heart Disease", "name_ar": "مرض القلب الإقفاري المزمن", "prevalence": 5.5, "category": "Cardiovascular"},
    {"icd10": "N18", "name_en": "Chronic Kidney Disease", "name_ar": "مرض الكلى المزمن", "prevalence": 3.8, "category": "Renal"},
    {"icd10": "F32", "name_en": "Major Depressive Disorder", "name_ar": "اضطراب اكتئابي رئيسي", "prevalence": 4.5, "category": "Mental Health"},
    {"icd10": "M54", "name_en": "Dorsalgia (Back Pain)", "name_ar": "آلام الظهر", "prevalence": 6.2, "category": "Musculoskeletal"},
    {"icd10": "K21", "name_en": "Gastroesophageal Reflux Disease", "name_ar": "مرض الارتجاع المعدي المريئي", "prevalence": 5.8, "category": "Gastrointestinal"},
    {"icd10": "J06", "name_en": "Acute Upper Respiratory Infection", "name_ar": "عدوى الجهاز التنفسي العلوي الحادة", "prevalence": 8.2, "category": "Respiratory"},
    {"icd10": "K29", "name_en": "Gastritis and Duodenitis", "name_ar": "التهاب المعدة والاثني عشر", "prevalence": 4.5, "category": "Gastrointestinal"},
    {"icd10": "M17", "name_en": "Osteoarthritis of Knee", "name_ar": "التهاب مفصل الركبة التنكسي", "prevalence": 3.2, "category": "Musculoskeletal"},
    {"icd10": "G43", "name_en": "Migraine", "name_ar": "الصداع النصفي", "prevalence": 3.8, "category": "Neurological"},
    {"icd10": "L20", "name_en": "Atopic Dermatitis", "name_ar": "التهاب الجلد التأتبي", "prevalence": 2.5, "category": "Dermatological"},
    {"icd10": "H52", "name_en": "Disorders of Refraction", "name_ar": "اضطرابات الانكسار", "prevalence": 4.2, "category": "Ophthalmological"},
    {"icd10": "E03", "name_en": "Hypothyroidism", "name_ar": "قصور الغدة الدرقية", "prevalence": 3.5, "category": "Endocrine"},
    {"icd10": "D50", "name_en": "Iron Deficiency Anemia", "name_ar": "فقر الدم بسبب نقص الحديد", "prevalence": 4.8, "category": "Hematological"},
    {"icd10": "N39", "name_en": "Urinary Tract Infection", "name_ar": "عدوى المسالك البولية", "prevalence": 3.5, "category": "Urological"},
    {"icd10": "J18", "name_en": "Pneumonia", "name_ar": "الالتهاب الرئوي", "prevalence": 2.8, "category": "Respiratory"},
    {"icd10": "I48", "name_en": "Atrial Fibrillation", "name_ar": "الرجفان الأذيني", "prevalence": 2.2, "category": "Cardiovascular"},
    {"icd10": "I50", "name_en": "Heart Failure", "name_ar": "فشل القلب", "prevalence": 2.5, "category": "Cardiovascular"},
    {"icd10": "E10", "name_en": "Type 1 Diabetes Mellitus", "name_ar": "السكري من النوع الأول", "prevalence": 1.8, "category": "Endocrine"},
    {"icd10": "G47", "name_en": "Sleep Disorders", "name_ar": "اضطرابات النوم", "prevalence": 3.2, "category": "Neurological"},
    {"icd10": "F41", "name_en": "Anxiety Disorders", "name_ar": "اضطرابات القلق", "prevalence": 4.2, "category": "Mental Health"},
    {"icd10": "M79", "name_en": "Soft Tissue Disorders", "name_ar": "اضطرابات الأنسجة الرخوة", "prevalence": 2.8, "category": "Musculoskeletal"},
    {"icd10": "K80", "name_en": "Cholelithiasis (Gallstones)", "name_ar": "حصوات المرارة", "prevalence": 2.2, "category": "Gastrointestinal"},
    {"icd10": "I63", "name_en": "Cerebral Infarction (Stroke)", "name_ar": "السكتة الدماغية", "prevalence": 1.5, "category": "Neurological"},
    {"icd10": "C34", "name_en": "Lung Cancer", "name_ar": "سرطان الرئة", "prevalence": 0.8, "category": "Oncology"},
    {"icd10": "C50", "name_en": "Breast Cancer", "name_ar": "سرطان الثدي", "prevalence": 1.2, "category": "Oncology"},
    {"icd10": "C61", "name_en": "Prostate Cancer", "name_ar": "سرطان البروستاتا", "prevalence": 0.9, "category": "Oncology"},
    {"icd10": "C18", "name_en": "Colon Cancer", "name_ar": "سرطان القولون", "prevalence": 0.7, "category": "Oncology"},
    {"icd10": "B34", "name_en": "Viral Infection", "name_ar": "عدوى فيروسية", "prevalence": 3.5, "category": "Infectious"},
    {"icd10": "A09", "name_en": "Gastroenteritis", "name_ar": "التهاب المعدة والأمعاء", "prevalence": 2.8, "category": "Infectious"},
    {"icd10": "J20", "name_en": "Acute Bronchitis", "name_ar": "التهاب الشعب الهوائية الحاد", "prevalence": 3.2, "category": "Respiratory"},
    {"icd10": "H10", "name_en": "Conjunctivitis", "name_ar": "التهاب الملتحمة", "prevalence": 2.5, "category": "Ophthalmological"},
    {"icd10": "L30", "name_en": "Dermatitis", "name_ar": "التهاب الجلد", "prevalence": 2.2, "category": "Dermatological"},
    {"icd10": "M25", "name_en": "Joint Disorders", "name_ar": "اضطرابات المفاصل", "prevalence": 2.8, "category": "Musculoskeletal"},
    {"icd10": "R10", "name_en": "Abdominal Pain", "name_ar": "آلام البطن", "prevalence": 3.5, "category": "Symptoms"},
    {"icd10": "R51", "name_en": "Headache", "name_ar": "صداع", "prevalence": 4.2, "category": "Symptoms"},
    {"icd10": "R05", "name_en": "Cough", "name_ar": "سعال", "prevalence": 3.8, "category": "Symptoms"},
    {"icd10": "R50", "name_en": "Fever", "name_ar": "حمى", "prevalence": 3.2, "category": "Symptoms"},
    {"icd10": "E55", "name_en": "Vitamin D Deficiency", "name_ar": "نقص فيتامين د", "prevalence": 6.5, "category": "Nutritional"},
    {"icd10": "E56", "name_en": "Vitamin B12 Deficiency", "name_ar": "نقص فيتامين ب12", "prevalence": 2.8, "category": "Nutritional"},
    {"icd10": "M81", "name_en": "Osteoporosis", "name_ar": "هشاشة العظام", "prevalence": 2.5, "category": "Musculoskeletal"},
    {"icd10": "N40", "name_en": "Benign Prostatic Hyperplasia", "name_ar": "تضخم البروستاتا الحميد", "prevalence": 2.2, "category": "Urological"},
    {"icd10": "H25", "name_en": "Cataract", "name_ar": "إعتام عدسة العين", "prevalence": 1.8, "category": "Ophthalmological"},
    {"icd10": "H40", "name_en": "Glaucoma", "name_ar": "الجلوكوما", "prevalence": 1.2, "category": "Ophthalmological"},
    {"icd10": "E05", "name_en": "Hyperthyroidism", "name_ar": "فرط نشاط الغدة الدرقية", "prevalence": 1.5, "category": "Endocrine"},
]


def check_ollama_connection() -> bool:
    """Check if Ollama is running and accessible."""
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def generate_diagnoses_with_ollama(n: int = 50) -> Optional[List[Dict]]:
    """
    Use Ollama LLM to generate Saudi-specific medical diagnoses.
    
    Args:
        n: Number of diagnoses to generate
        
    Returns:
        List of diagnosis dictionaries or None if generation fails
    """
    logger.info(f"🔍 Connecting to Ollama at {OLLAMA_HOST}...")
    
    if not check_ollama_connection():
        logger.warning("❌ Ollama is not accessible")
        return None
    
    prompt = f"""You are a medical coding expert in Saudi Arabia.

Generate a JSON array of the {n} most common medical diagnoses in Saudi Arabia.
Include ICD-10 code, English name, Arabic name, prevalence percentage, and category.

Format: JSON array only, no markdown, no explanations.
[
  {{"icd10": "E11", "name_en": "Type 2 Diabetes Mellitus", "name_ar": "السكري من النوع الثاني", "prevalence": 18.5, "category": "Endocrine"}},
  ...
]

Ensure prevalence rates reflect Saudi epidemiology:
- Diabetes: ~18-20%
- Hypertension: ~15-17%
- Obesity: ~10-12%
- Asthma: ~8-10%
- COPD: ~4-6%

CRITICAL: Return ONLY the JSON array, no markdown backticks, no explanations."""

    try:
        logger.info(f"📤 Sending request to Ollama ({OLLAMA_MODEL})...")
        
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 4096
                }
            },
            timeout=120
        )
        
        if response.status_code != 200:
            logger.error(f"❌ Ollama returned status {response.status_code}")
            return None
        
        result = response.json()
        generated_text = result.get('response', '')
        
        # Try to extract JSON from response
        json_match = re.search(r'\[[\s\S]*\]', generated_text)
        if json_match:
            diagnoses = json.loads(json_match.group())
            logger.info(f"✅ Generated {len(diagnoses)} diagnoses from Ollama")
            return diagnoses
        else:
            logger.warning("❌ Could not extract JSON from Ollama response")
            return None
            
    except requests.exceptions.Timeout:
        logger.error("❌ Ollama request timed out")
        return None
    except json.JSONDecodeError as e:
        logger.error(f"❌ Failed to parse Ollama response as JSON: {e}")
        return None
    except Exception as e:
        logger.error(f"❌ Unexpected error with Ollama: {e}")
        return None


def validate_diagnoses(diagnoses: List[Dict]) -> Dict[str, bool]:
    """
    Validate the generated diagnoses.
    
    Args:
        diagnoses: List of diagnosis dictionaries
        
    Returns:
        Dictionary of validation results
    """
    validations = {}
    
    # Check ICD-10 format (letter followed by 2-3 digits)
    icd10_pattern = re.compile(r'^[A-Z]\d{2,3}$')
    valid_icd10 = all(
        icd10_pattern.match(d.get('icd10', '')) 
        for d in diagnoses
    )
    validations['valid_icd10_format'] = valid_icd10
    
    # Check required fields
    required_fields = ['icd10', 'name_en', 'name_ar', 'prevalence', 'category']
    has_all_fields = all(
        all(field in d for field in required_fields)
        for d in diagnoses
    )
    validations['has_required_fields'] = has_all_fields
    
    # Check prevalence is numeric and reasonable
    prevalences = [d.get('prevalence', 0) for d in diagnoses]
    valid_prevalence = all(
        isinstance(p, (int, float)) and 0 <= p <= 100 
        for p in prevalences
    )
    validations['valid_prevalence'] = valid_prevalence
    
    # Check total prevalence is reasonable (should be < 200% for top 50)
    total_prevalence = sum(prevalences)
    validations['reasonable_total_prevalence'] = 50 <= total_prevalence <= 250
    
    # Check no duplicates
    icd10_codes = [d.get('icd10') for d in diagnoses]
    validations['no_duplicates'] = len(icd10_codes) == len(set(icd10_codes))
    
    return validations


def save_to_json(diagnoses: List[Dict], output_path: str) -> None:
    """Save diagnoses to JSON file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(diagnoses, f, ensure_ascii=False, indent=2)
    
    logger.info(f"💾 Saved {len(diagnoses)} diagnoses to {output_path}")


def save_to_database(diagnoses: List[Dict]) -> None:
    """Save diagnoses to PostgreSQL database."""
    try:
        engine = create_engine(DATABASE_URL)
        
        with engine.connect() as conn:
            # Clear existing data
            conn.execute(text("DELETE FROM diagnoses_catalog"))
            
            # Insert new diagnoses
            for dx in diagnoses:
                conn.execute(
                    text("""
                        INSERT INTO diagnoses_catalog 
                        (icd10_code, name_en, name_ar, category, prevalence_pct)
                        VALUES (:icd10, :name_en, :name_ar, :category, :prevalence)
                    """),
                    {
                        'icd10': dx['icd10'],
                        'name_en': dx['name_en'],
                        'name_ar': dx['name_ar'],
                        'category': dx['category'],
                        'prevalence': dx['prevalence']
                    }
                )
            
            conn.commit()
        
        logger.info(f"📊 Saved {len(diagnoses)} diagnoses to PostgreSQL")
        
    except Exception as e:
        logger.error(f"❌ Failed to save to database: {e}")
        raise


def generate_diagnoses(use_ollama: bool = True) -> List[Dict]:
    """
    Main function to generate diagnoses.
    
    Args:
        use_ollama: Whether to try Ollama first (falls back to predefined)
        
    Returns:
        List of diagnosis dictionaries
    """
    diagnoses = None
    
    if use_ollama:
        diagnoses = generate_diagnoses_with_ollama(50)
    
    if diagnoses is None:
        logger.info("📋 Using fallback diagnoses (predefined list)")
        diagnoses = FALLBACK_DIAGNOSES
    
    # Validate
    validations = validate_diagnoses(diagnoses)
    logger.info(f"✅ Validation results: {validations}")
    
    if not all(validations.values()):
        failed = [k for k, v in validations.items() if not v]
        logger.warning(f"⚠️ Some validations failed: {failed}")
    
    return diagnoses


def main():
    """Main entry point."""
    logger.info("🏥 Tawuniya Diagnosis Generator")
    logger.info("=" * 50)
    
    # Generate diagnoses
    diagnoses = generate_diagnoses(use_ollama=True)
    
    # Calculate statistics
    total_prevalence = sum(d['prevalence'] for d in diagnoses)
    categories = set(d['category'] for d in diagnoses)
    
    logger.info(f"\n📊 Statistics:")
    logger.info(f"   Total diagnoses: {len(diagnoses)}")
    logger.info(f"   Total prevalence: {total_prevalence:.1f}%")
    logger.info(f"   Categories: {len(categories)}")
    
    # Save to JSON
    output_path = "data/external/diagnoses_catalog.json"
    save_to_json(diagnoses, output_path)
    
    # Save to database
    try:
        save_to_database(diagnoses)
    except Exception as e:
        logger.warning(f"⚠️ Database save failed (continuing): {e}")
    
    logger.info("\n✅ Diagnosis generation complete!")
    
    return diagnoses


if __name__ == "__main__":
    main()
