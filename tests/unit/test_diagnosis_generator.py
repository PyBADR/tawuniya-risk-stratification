"""
Unit tests for diagnosis generator module.

Run with: pytest tests/unit/test_diagnosis_generator.py -v
"""

import pytest
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.generators.diagnosis_generator import (
    FALLBACK_DIAGNOSES,
    validate_diagnoses,
    generate_diagnoses
)


class TestFallbackDiagnoses:
    """Tests for the fallback diagnoses list."""
    
    def test_fallback_has_50_diagnoses(self):
        """Fallback should have exactly 50 diagnoses."""
        assert len(FALLBACK_DIAGNOSES) == 50
    
    def test_fallback_has_required_fields(self):
        """Each diagnosis should have all required fields."""
        required_fields = ['icd10', 'name_en', 'name_ar', 'prevalence', 'category']
        
        for dx in FALLBACK_DIAGNOSES:
            for field in required_fields:
                assert field in dx, f"Missing field {field} in {dx}"
    
    def test_fallback_icd10_format(self):
        """ICD-10 codes should be valid format."""
        import re
        pattern = re.compile(r'^[A-Z]\d{2,3}$')
        
        for dx in FALLBACK_DIAGNOSES:
            assert pattern.match(dx['icd10']), f"Invalid ICD-10: {dx['icd10']}"
    
    def test_fallback_no_duplicates(self):
        """No duplicate ICD-10 codes."""
        codes = [dx['icd10'] for dx in FALLBACK_DIAGNOSES]
        assert len(codes) == len(set(codes)), "Duplicate ICD-10 codes found"
    
    def test_fallback_prevalence_reasonable(self):
        """Prevalence values should be between 0 and 100."""
        for dx in FALLBACK_DIAGNOSES:
            assert 0 <= dx['prevalence'] <= 100, f"Invalid prevalence: {dx['prevalence']}"
    
    def test_fallback_has_arabic_names(self):
        """Arabic names should contain Arabic characters."""
        import re
        arabic_pattern = re.compile(r'[\u0600-\u06FF]')
        
        for dx in FALLBACK_DIAGNOSES:
            assert arabic_pattern.search(dx['name_ar']), f"No Arabic in: {dx['name_ar']}"


class TestValidateDiagnoses:
    """Tests for the validation function."""
    
    def test_validate_valid_diagnoses(self):
        """Validation should pass for valid diagnoses."""
        result = validate_diagnoses(FALLBACK_DIAGNOSES)
        
        assert result['valid_icd10_format'] is True
        assert result['has_required_fields'] is True
        assert result['valid_prevalence'] is True
        assert result['no_duplicates'] is True
    
    def test_validate_invalid_icd10(self):
        """Validation should fail for invalid ICD-10."""
        invalid = [{'icd10': 'INVALID', 'name_en': 'Test', 'name_ar': 'اختبار', 'prevalence': 1.0, 'category': 'Test'}]
        result = validate_diagnoses(invalid)
        
        assert result['valid_icd10_format'] is False
    
    def test_validate_missing_fields(self):
        """Validation should fail for missing fields."""
        invalid = [{'icd10': 'E11'}]  # Missing other fields
        result = validate_diagnoses(invalid)
        
        assert result['has_required_fields'] is False
    
    def test_validate_duplicate_codes(self):
        """Validation should fail for duplicate codes."""
        invalid = [
            {'icd10': 'E11', 'name_en': 'Test1', 'name_ar': 'اختبار', 'prevalence': 1.0, 'category': 'Test'},
            {'icd10': 'E11', 'name_en': 'Test2', 'name_ar': 'اختبار', 'prevalence': 2.0, 'category': 'Test'}
        ]
        result = validate_diagnoses(invalid)
        
        assert result['no_duplicates'] is False


class TestGenerateDiagnoses:
    """Tests for the main generation function."""
    
    def test_generate_returns_list(self):
        """Generate should return a list."""
        result = generate_diagnoses(use_ollama=False)
        assert isinstance(result, list)
    
    def test_generate_fallback_works(self):
        """Fallback generation should work."""
        result = generate_diagnoses(use_ollama=False)
        assert len(result) == 50
    
    def test_generate_returns_valid_data(self):
        """Generated data should pass validation."""
        result = generate_diagnoses(use_ollama=False)
        validations = validate_diagnoses(result)
        
        assert all(validations.values())


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
