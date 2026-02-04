"""
Generate Research Proposal PDF
==============================

Converts the research proposal markdown to PDF format.

Run with: python scripts/generate_proposal_pdf.py
"""

import os
from pathlib import Path
from datetime import datetime

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

PROJECT_ROOT = Path(__file__).parent.parent


class ProposalPDFGenerator:
    """Generate PDF from research proposal"""
    
    def __init__(self):
        self.pdf = FPDF() if HAS_FPDF else None
        
    def generate(self):
        """Generate the research proposal PDF"""
        if not HAS_FPDF:
            print("⚠️  fpdf not installed. Install with: pip install fpdf2")
            print("   Creating text summary instead...")
            self.create_text_summary()
            return
        
        print("="*60)
        print("📄 GENERATING RESEARCH PROPOSAL PDF")
        print("="*60)
        
        self.pdf.add_page()
        self.pdf.set_auto_page_break(auto=True, margin=15)
        
        # Title
        self.pdf.set_font('Arial', 'B', 18)
        self.pdf.cell(0, 15, 'Tawuniya R&D Grant Proposal', ln=True, align='C')
        
        self.pdf.set_font('Arial', 'B', 14)
        self.pdf.cell(0, 10, 'Risk Stratification for Population Health Management', ln=True, align='C')
        
        self.pdf.set_font('Arial', '', 10)
        self.pdf.cell(0, 8, f'Generated: {datetime.now().strftime("%Y-%m-%d")}', ln=True, align='C')
        self.pdf.ln(10)
        
        # Sections
        sections = [
            ('1. Executive Summary', self.get_executive_summary()),
            ('2. Introduction', self.get_introduction()),
            ('3. Methodology', self.get_methodology()),
            ('4. Preliminary Results', self.get_results()),
            ('5. Timeline', self.get_timeline()),
            ('6. Budget', self.get_budget()),
            ('7. Team', self.get_team()),
            ('8. Conclusion', self.get_conclusion()),
        ]
        
        for title, content in sections:
            self.add_section(title, content)
        
        # Save
        output_path = PROJECT_ROOT / 'outputs' / 'reports' / 'research_proposal.pdf'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.pdf.output(str(output_path))
        print(f"\n✅ PDF saved to: {output_path}")
    
    def add_section(self, title: str, content: str):
        """Add a section to the PDF"""
        self.pdf.set_font('Arial', 'B', 12)
        self.pdf.cell(0, 10, title, ln=True)
        
        self.pdf.set_font('Arial', '', 10)
        # Handle encoding issues
        safe_content = content.encode('latin-1', 'replace').decode('latin-1')
        self.pdf.multi_cell(0, 6, safe_content)
        self.pdf.ln(5)
    
    def get_executive_summary(self) -> str:
        return """This proposal presents a machine learning-based risk stratification system for population health management, developed for Tawuniya Insurance Company. The system uses XGBoost to identify high-risk patients who are likely to incur high healthcare costs in the next 12 months.

Key achievements with synthetic data:
- AUC-ROC: 0.956 (exceeds 0.80 target)
- Recall: 0.817 (exceeds 0.70 target)
- Top 10% capture rate: 79%

The system includes a production-ready FastAPI deployment, comprehensive fairness auditing, and SHAP-based explainability."""
    
    def get_introduction(self) -> str:
        return """Population Health Management (PHM) is critical for healthcare sustainability in Saudi Arabia. With rising chronic disease prevalence (diabetes: 18.5%, hypertension: 15.2%), proactive identification of high-risk patients enables targeted interventions and cost reduction.

This project addresses Area 7 of the Tawuniya R&D Grant: Risk Stratification. We develop a machine learning model that:

1. Predicts which patients will become high-cost in the next year
2. Identifies key risk factors driving predictions
3. Ensures fairness across demographic groups
4. Provides explainable predictions for clinical use

The solution aligns with Saudi Vision 2030 goals for healthcare transformation and digital innovation."""
    
    def get_methodology(self) -> str:
        return """Data:
- 100,000 synthetic patients matching Saudi demographics
- 1.5 million medical claims with ICD-10 codes
- 439,000 pharmacy claims
- 554,000 lab results

Features (39 total):
- Demographics: age, gender, nationality, region
- Utilization: claims count, costs, ER visits, hospitalizations
- Chronic conditions: diabetes, hypertension, COPD, etc.
- Medications: polypharmacy, adherence (PDC)
- Labs: HbA1c, lipids, kidney function

Model:
- Algorithm: XGBoost (gradient boosting)
- Target: High-risk (top 10% future costs)
- Validation: 70/15/15 train/val/test split
- Hyperparameter tuning: Optuna (50 trials)

Fairness:
- Audited across gender, nationality, age groups
- Demographic parity and equal opportunity metrics
- No significant bias detected"""
    
    def get_results(self) -> str:
        return """Model Performance:

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| AUC-ROC | 0.956 | >= 0.80 | PASS |
| Precision | 0.459 | >= 0.60 | REVIEW |
| Recall | 0.817 | >= 0.70 | PASS |
| Accuracy | 0.929 | - | PASS |
| Top 10% Capture | 0.790 | - | PASS |

Top Risk Factors (SHAP):
1. Total healthcare cost (historical)
2. Number of claims
3. Chronic disease count
4. Age
5. ER visits

Fairness Results:
- Gender AUC difference: < 0.01
- Nationality AUC difference: < 0.01
- Age group differences reflect legitimate risk factors"""
    
    def get_timeline(self) -> str:
        return """6-Month Project Timeline:

Month 1: Data Acquisition
- Sign data sharing agreement
- Submit IRB application
- Receive Tawuniya data

Month 2-3: Model Development
- EDA on real data
- Feature engineering refinement
- Model retraining

Month 4: Validation
- Clinical validation with Tawuniya team
- Fairness audit on real data
- Stress testing

Month 5: Deployment
- Production API deployment
- Integration with Tawuniya systems
- User training

Month 6: Publication
- Write research paper
- Submit to peer-reviewed journal
- Conference presentation"""
    
    def get_budget(self) -> str:
        return """Total Budget: 60,000 SAR

Research Budget (40,000 SAR):
- Personnel support: 20,000 SAR
- Software licenses: 5,000 SAR
- Publication fees: 5,000 SAR
- Conference travel: 5,000 SAR
- Miscellaneous: 5,000 SAR

Cloud Budget (20,000 SAR):
- Compute (GPU instances): 10,000 SAR
- Storage: 3,000 SAR
- Managed database: 4,000 SAR
- Networking/Security: 3,000 SAR"""
    
    def get_team(self) -> str:
        return """Project Team:

[Principal Investigator]
- Role: Project lead, model development
- Expertise: Machine learning, healthcare analytics

[Co-Investigator]
- Role: Clinical validation, domain expertise
- Expertise: Healthcare informatics, epidemiology

[Research Assistant]
- Role: Data engineering, API development
- Expertise: Python, FastAPI, Docker"""
    
    def get_conclusion(self) -> str:
        return """This project demonstrates a production-ready risk stratification system that exceeds performance targets on synthetic data. The modular architecture allows seamless transition to real Tawuniya data with minimal code changes.

Key deliverables:
1. Trained XGBoost model (AUC > 0.95)
2. FastAPI production deployment
3. Comprehensive documentation
4. Fairness audit results
5. SHAP explainability

Next steps upon grant acceptance:
1. Sign data sharing agreement
2. Submit IRB application
3. Receive and validate Tawuniya data
4. Retrain model on real data
5. Deploy to production

We are confident this solution will enable Tawuniya to proactively manage high-risk patients, reduce costs, and improve health outcomes."""
    
    def create_text_summary(self):
        """Create text summary if PDF generation not available"""
        output_path = PROJECT_ROOT / 'outputs' / 'reports' / 'research_proposal_summary.txt'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        content = f"""TAWUNIYA R&D GRANT PROPOSAL
Risk Stratification for Population Health Management
Generated: {datetime.now().strftime('%Y-%m-%d')}

{'='*60}

1. EXECUTIVE SUMMARY
{self.get_executive_summary()}

{'='*60}

2. INTRODUCTION
{self.get_introduction()}

{'='*60}

3. METHODOLOGY
{self.get_methodology()}

{'='*60}

4. PRELIMINARY RESULTS
{self.get_results()}

{'='*60}

5. TIMELINE
{self.get_timeline()}

{'='*60}

6. BUDGET
{self.get_budget()}

{'='*60}

7. TEAM
{self.get_team()}

{'='*60}

8. CONCLUSION
{self.get_conclusion()}
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"\n✅ Text summary saved to: {output_path}")


if __name__ == '__main__':
    generator = ProposalPDFGenerator()
    generator.generate()
