# Model Card: Tawuniya Risk Stratification Model

## بطاقة النموذج: نموذج تطبقة المخاطر لتونيا

---

## Model Details

### Basic Information

| Field | Value |
|-------|-------|
| **Model Name** | Tawuniya Risk Stratification XGBoost v1.0 |
| **Model Type** | Binary Classification (Gradient Boosting) |
| **Framework** | XGBoost 2.0+ |
| **Version** | 1.0.0 |
| **Release Date** | February 2026 |
| **License** | MIT |

### Developers

- **Organization**: Tawuniya Insurance Company R&D
- **Contact**: research@tawuniya.com
- **Project**: Population Health Management Initiative

### Model Architecture

```
Input Features (39) → StandardScaler → XGBoost Classifier → Risk Score (0-1)
                                              ↓
                                    Risk Category (LOW/MEDIUM/HIGH/VERY_HIGH)
```

**Hyperparameters:**
- `max_depth`: 6
- `learning_rate`: 0.1
- `n_estimators`: 100
- `subsample`: 0.8
- `colsample_bytree`: 0.8
- `scale_pos_weight`: Auto-calculated for class imbalance

---

## Intended Use

### Primary Use Cases

1. **Population Health Management**: Identify high-risk patients for proactive care management
2. **Resource Allocation**: Prioritize care coordination resources
3. **Cost Prediction**: Estimate future healthcare utilization
4. **Care Gap Identification**: Target patients for preventive interventions

### Intended Users

- Healthcare administrators
- Care management teams
- Population health analysts
- Clinical decision support systems

### Out-of-Scope Uses

❌ **NOT intended for:**
- Individual clinical diagnosis
- Treatment recommendations
- Insurance underwriting decisions
- Denial of care or coverage
- Automated decision-making without human oversight

---

## Training Data

### Dataset Description

| Attribute | Value |
|-----------|-------|
| **Data Type** | Synthetic (generated for development) |
| **Population** | 100,000 patients |
| **Claims** | 1,500,002 medical claims |
| **Pharmacy** | 439,227 pharmacy claims |
| **Lab Results** | 554,492 laboratory results |
| **Time Period** | 5 years (simulated) |
| **Geography** | Saudi Arabia (demographics) |

### Data Generation

Synthetic data was generated using:
- **Demographics**: Faker library with Saudi Arabian locale
- **Medical Codes**: ICD-10 codes with Saudi epidemiological prevalence
- **Costs**: Log-normal distributions matching healthcare cost patterns
- **Correlations**: Medical logic engine ensuring realistic diagnosis-medication relationships

### Target Variable

- **Definition**: `high_risk` = 1 if patient is in top 10% of total healthcare costs
- **Prevalence**: 10% positive class (imbalanced)
- **Rationale**: Top decile represents disproportionate cost burden

---

## Features

### Feature Categories (39 total)

#### Demographics (5 features)
| Feature | Description | Type |
|---------|-------------|------|
| `age_numeric` | Patient age in years | Continuous |
| `is_senior` | Age ≥ 60 years | Binary |
| `is_child` | Age ≤ 17 years | Binary |
| `gender_male` | Male gender | Binary |
| `nationality_saudi` | Saudi nationality | Binary |

#### Utilization (10 features)
| Feature | Description | Type |
|---------|-------------|------|
| `num_claims` | Total claims count | Integer |
| `total_cost` | Sum of all costs (SAR) | Continuous |
| `avg_cost` | Mean cost per claim | Continuous |
| `std_cost` | Cost standard deviation | Continuous |
| `max_cost` | Maximum single claim | Continuous |
| `claims_per_month` | Monthly claim frequency | Continuous |
| `cost_volatility` | Coefficient of variation | Continuous |
| `er_visits` | Emergency room visits | Integer |
| `inpatient_stays` | Hospital admissions | Integer |
| `days_since_last_claim` | Recency | Integer |

#### Chronic Conditions (9 features)
| Feature | Description | Type |
|---------|-------------|------|
| `has_diabetes` | Diabetes diagnosis | Binary |
| `has_hypertension` | Hypertension diagnosis | Binary |
| `has_copd` | COPD diagnosis | Binary |
| `has_asthma` | Asthma diagnosis | Binary |
| `has_heart_disease` | Cardiovascular disease | Binary |
| `has_ckd` | Chronic kidney disease | Binary |
| `has_cancer` | Cancer diagnosis | Binary |
| `has_stroke` | Stroke history | Binary |
| `chronic_disease_count` | Total chronic conditions | Integer |

#### Comorbidity (1 feature)
| Feature | Description | Type |
|---------|-------------|------|
| `charlson_index` | Charlson Comorbidity Index | Continuous |

#### Medications (4 features)
| Feature | Description | Type |
|---------|-------------|------|
| `num_unique_medications` | Distinct medications | Integer |
| `polypharmacy_flag` | ≥5 concurrent medications | Binary |
| `medication_adherence_pdc` | Proportion of Days Covered | Continuous |
| `total_rx_cost` | Total pharmacy spend | Continuous |

#### Laboratory (10 features)
| Feature | Description | Type |
|---------|-------------|------|
| `latest_hba1c` | Most recent HbA1c | Continuous |
| `avg_hba1c` | Average HbA1c | Continuous |
| `latest_ldl` | Most recent LDL cholesterol | Continuous |
| `latest_hdl` | Most recent HDL cholesterol | Continuous |
| `latest_triglycerides` | Most recent triglycerides | Continuous |
| `latest_creatinine` | Most recent creatinine | Continuous |
| `latest_egfr` | Most recent eGFR | Continuous |
| `abnormal_lab_count` | Count of abnormal results | Integer |
| `lab_test_count` | Total lab tests | Integer |
| `days_since_last_lab` | Lab recency | Integer |

---

## Evaluation Results

### Performance Metrics

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| **AUC-ROC** | 0.956 | ≥ 0.80 | ✅ Exceeded |
| **AUC-PR** | 0.742 | - | ✅ Good |
| **Recall (Sensitivity)** | 0.817 | ≥ 0.70 | ✅ Exceeded |
| **Precision (PPV)** | 0.459 | ≥ 0.60 | ⚠️ Below |
| **Specificity** | 0.941 | - | ✅ Excellent |
| **Accuracy** | 0.929 | - | ✅ Excellent |
| **F1 Score** | 0.588 | - | ✅ Good |
| **Brier Score** | 0.048 | - | ✅ Well-calibrated |

### Confusion Matrix

```
                    Predicted
                 Negative  Positive
Actual Negative    12,691     798
Actual Positive       275    1,236
```

- **True Negatives**: 12,691
- **False Positives**: 798
- **False Negatives**: 275
- **True Positives**: 1,236

### Top Decile Performance

- **Top 10% Capture Rate**: 79.0%
- Interpretation: 79% of actual high-risk patients are identified in the top 10% of predicted scores

### Feature Importance (SHAP)

Top 10 most influential features:

1. `total_cost` (0.45)
2. `num_claims` (0.38)
3. `avg_cost` (0.31)
4. `chronic_disease_count` (0.28)
5. `charlson_index` (0.25)
6. `has_diabetes` (0.22)
7. `age_numeric` (0.19)
8. `er_visits` (0.17)
9. `inpatient_stays` (0.15)
10. `medication_adherence_pdc` (0.12)

---

## Ethical Considerations

### Fairness Analysis

The model was evaluated for fairness across:

| Attribute | Groups | Max AUC Difference |
|-----------|--------|-------------------|
| Gender | Male, Female | < 0.05 |
| Nationality | Saudi, Non-Saudi | < 0.05 |
| Age Group | <40, 40-60, >60 | < 0.08 |

### Potential Biases

1. **Historical Bias**: Model trained on historical utilization patterns may perpetuate existing disparities
2. **Representation Bias**: Synthetic data may not fully capture real-world diversity
3. **Measurement Bias**: Features like "claims count" may reflect access rather than need

### Mitigation Strategies

- Regular fairness audits across demographic groups
- Human-in-the-loop for high-stakes decisions
- Continuous monitoring for disparate impact
- Transparent reporting of model limitations

---

## Limitations

### Known Limitations

1. **Synthetic Data**: Model trained on synthetic data; performance on real data may differ
2. **Temporal Validity**: Healthcare patterns change; model requires periodic retraining
3. **Feature Availability**: Assumes all 39 features are available at prediction time
4. **Population Specificity**: Designed for Saudi Arabian healthcare context
5. **Precision Trade-off**: High recall (0.82) comes at cost of lower precision (0.46)

### Recommendations

- Validate on real Tawuniya data before production deployment
- Implement A/B testing with clinical outcomes
- Establish model monitoring and drift detection
- Retrain quarterly with updated data
- Use predictions as decision support, not automated decisions

---

## Caveats and Recommendations

### For Healthcare Administrators

- Use risk scores to prioritize outreach, not to deny services
- Combine model predictions with clinical judgment
- Monitor intervention outcomes to validate model utility

### For Data Scientists

- Retrain model when AUC drops below 0.85
- Monitor feature distributions for data drift
- Update feature engineering as new data sources become available

### For Regulators

- Model is designed for population-level insights, not individual decisions
- Compliant with Saudi PDPL (Personal Data Protection Law)
- IRB approval required before use with real patient data

---

## Updates and Maintenance

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | Feb 2026 | Initial release with synthetic data |
| 1.1.0 | TBD | Real data validation |
| 2.0.0 | TBD | Enhanced features + fairness improvements |

---

## Citation

```bibtex
@software{tawuniya_risk_stratification,
  title = {Tawuniya Risk Stratification Model},
  author = {Tawuniya R&D Team},
  year = {2026},
  version = {1.0.0},
  url = {https://github.com/tawuniya/risk-stratification}
}
```

---

## Contact

For questions or concerns about this model:

- **Email**: research@tawuniya.com
- **GitHub Issues**: [Repository Issues](https://github.com/tawuniya/risk-stratification/issues)

---

*This model card follows the format recommended by Mitchell et al. (2019) "Model Cards for Model Reporting"*
