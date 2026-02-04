"""
Fairness Audit Script for Tawuniya Risk Stratification Model

This script evaluates model fairness across sensitive demographic attributes:
- Gender (Male vs Female)
- Nationality (Saudi vs Non-Saudi)
- Age Group (Young, Middle, Senior)

Metrics computed:
- Demographic Parity Difference
- Equal Opportunity Difference
- Equalized Odds Difference
- AUC difference across groups
"""

import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, 
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split
from datetime import datetime
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_MATRIX_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'feature_matrix.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'xgboost_model_latest.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler_latest.pkl')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'reports')

def load_data_and_model():
    """Load feature matrix and trained model"""
    print("📊 Loading data and model...")
    
    # Load feature matrix
    df = pd.read_csv(FEATURE_MATRIX_PATH)
    print(f"   Loaded {len(df):,} patients")
    
    # Load model and scaler
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("   Model and scaler loaded")
    
    return df, model, scaler

def prepare_test_data(df, scaler, test_size=0.15, random_state=42):
    """Prepare test dataset for fairness evaluation"""
    print("\n🔄 Preparing test data...")
    
    # Define feature columns (exclude patient_id and target)
    feature_cols = [col for col in df.columns if col not in ['patient_id', 'high_risk']]
    
    X = df[feature_cols]
    y = df['high_risk']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Get indices for sensitive features before scaling
    test_indices = X_test.index
    sensitive_features = {
        'gender_male': df.loc[test_indices, 'gender_male'].values,
        'nationality_saudi': df.loc[test_indices, 'nationality_saudi'].values,
        'is_senior': df.loc[test_indices, 'is_senior'].values,
        'age_numeric': df.loc[test_indices, 'age_numeric'].values
    }
    
    # Scale features
    X_test_scaled = scaler.transform(X_test)
    
    print(f"   Test set size: {len(X_test):,}")
    print(f"   Positive rate: {y_test.mean()*100:.1f}%")
    
    return X_test_scaled, y_test.values, sensitive_features, feature_cols

def compute_group_metrics(y_true, y_pred, y_pred_proba):
    """Compute metrics for a single group"""
    
    if len(y_true) == 0 or y_true.sum() == 0:
        return None
    
    try:
        auc = roc_auc_score(y_true, y_pred_proba)
    except:
        auc = 0.5
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    # Rates
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate (Recall)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate (Specificity)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
    
    # Precision
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    # Positive prediction rate (for demographic parity)
    positive_rate = (tp + fp) / len(y_true) if len(y_true) > 0 else 0
    
    return {
        'n': int(len(y_true)),
        'n_positive': int(y_true.sum()),
        'prevalence': float(y_true.mean()),
        'auc': float(auc),
        'precision': float(precision),
        'recall': float(tpr),
        'f1': float(2 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0,
        'tpr': float(tpr),
        'fpr': float(fpr),
        'tnr': float(tnr),
        'fnr': float(fnr),
        'positive_rate': float(positive_rate)
    }

def audit_attribute(name, values, y_true, y_pred, y_pred_proba, group_labels=None):
    """Audit fairness for a single sensitive attribute"""
    
    print(f"\n📋 Auditing: {name}")
    
    unique_values = np.unique(values)
    
    if group_labels is None:
        group_labels = {v: str(v) for v in unique_values}
    
    group_metrics = {}
    
    for val in unique_values:
        mask = (values == val)
        label = group_labels.get(val, str(val))
        
        metrics = compute_group_metrics(
            y_true[mask], 
            y_pred[mask], 
            y_pred_proba[mask]
        )
        
        if metrics:
            group_metrics[label] = metrics
            print(f"   {label}: n={metrics['n']:,}, AUC={metrics['auc']:.3f}, "
                  f"Recall={metrics['recall']:.3f}, Precision={metrics['precision']:.3f}")
    
    # Compute fairness metrics
    fairness = compute_fairness_metrics(group_metrics)
    
    return {
        'attribute': name,
        'groups': group_metrics,
        'fairness_metrics': fairness
    }

def compute_fairness_metrics(group_metrics):
    """Compute fairness indicators across groups"""
    
    if len(group_metrics) < 2:
        return {}
    
    # Extract metrics
    aucs = [m['auc'] for m in group_metrics.values()]
    tprs = [m['tpr'] for m in group_metrics.values()]
    fprs = [m['fpr'] for m in group_metrics.values()]
    positive_rates = [m['positive_rate'] for m in group_metrics.values()]
    
    # Demographic Parity Difference
    # |P(Y_pred=1|A=0) - P(Y_pred=1|A=1)|
    demographic_parity_diff = max(positive_rates) - min(positive_rates)
    
    # Equal Opportunity Difference
    # |TPR(A=0) - TPR(A=1)|
    equal_opportunity_diff = max(tprs) - min(tprs)
    
    # Equalized Odds Difference
    # max(|TPR diff|, |FPR diff|)
    tpr_diff = max(tprs) - min(tprs)
    fpr_diff = max(fprs) - min(fprs)
    equalized_odds_diff = max(tpr_diff, fpr_diff)
    
    # AUC Difference
    auc_diff = max(aucs) - min(aucs)
    
    # Thresholds for fairness (commonly used)
    THRESHOLD = 0.10  # 10% difference threshold
    
    return {
        'demographic_parity_difference': round(demographic_parity_diff, 4),
        'demographic_parity_fair': demographic_parity_diff < THRESHOLD,
        'equal_opportunity_difference': round(equal_opportunity_diff, 4),
        'equal_opportunity_fair': equal_opportunity_diff < THRESHOLD,
        'equalized_odds_difference': round(equalized_odds_diff, 4),
        'equalized_odds_fair': equalized_odds_diff < THRESHOLD,
        'auc_difference': round(auc_diff, 4),
        'auc_fair': auc_diff < 0.05,  # Stricter threshold for AUC
        'threshold_used': THRESHOLD
    }

def create_age_groups(age_numeric):
    """Create age group categories"""
    age_groups = np.zeros(len(age_numeric), dtype=int)
    age_groups[age_numeric < 40] = 0  # Young
    age_groups[(age_numeric >= 40) & (age_numeric < 60)] = 1  # Middle
    age_groups[age_numeric >= 60] = 2  # Senior
    return age_groups

def run_fairness_audit():
    """Run complete fairness audit"""
    
    print("=" * 60)
    print("🔍 FAIRNESS AUDIT - Tawuniya Risk Stratification Model")
    print("=" * 60)
    
    # Load data and model
    df, model, scaler = load_data_and_model()
    
    # Prepare test data
    X_test, y_test, sensitive_features, feature_cols = prepare_test_data(df, scaler)
    
    # Get predictions
    print("\n🤖 Generating predictions...")
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    print(f"   Predictions generated for {len(y_test):,} patients")
    
    # Audit results
    audit_results = {
        'timestamp': datetime.now().isoformat(),
        'test_set_size': int(len(y_test)),
        'overall_metrics': compute_group_metrics(y_test, y_pred, y_pred_proba),
        'audits': []
    }
    
    # 1. Gender Audit
    gender_audit = audit_attribute(
        name='Gender',
        values=sensitive_features['gender_male'],
        y_true=y_test,
        y_pred=y_pred,
        y_pred_proba=y_pred_proba,
        group_labels={0: 'Female', 1: 'Male'}
    )
    audit_results['audits'].append(gender_audit)
    
    # 2. Nationality Audit
    nationality_audit = audit_attribute(
        name='Nationality',
        values=sensitive_features['nationality_saudi'],
        y_true=y_test,
        y_pred=y_pred,
        y_pred_proba=y_pred_proba,
        group_labels={0: 'Non-Saudi', 1: 'Saudi'}
    )
    audit_results['audits'].append(nationality_audit)
    
    # 3. Age Group Audit
    age_groups = create_age_groups(sensitive_features['age_numeric'])
    age_audit = audit_attribute(
        name='Age Group',
        values=age_groups,
        y_true=y_test,
        y_pred=y_pred,
        y_pred_proba=y_pred_proba,
        group_labels={0: 'Young (<40)', 1: 'Middle (40-59)', 2: 'Senior (60+)'}
    )
    audit_results['audits'].append(age_audit)
    
    # 4. Senior Status Audit
    senior_audit = audit_attribute(
        name='Senior Status',
        values=sensitive_features['is_senior'],
        y_true=y_test,
        y_pred=y_pred,
        y_pred_proba=y_pred_proba,
        group_labels={0: 'Non-Senior', 1: 'Senior (60+)'}
    )
    audit_results['audits'].append(senior_audit)
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 FAIRNESS SUMMARY")
    print("=" * 60)
    
    all_fair = True
    for audit in audit_results['audits']:
        fm = audit['fairness_metrics']
        attr = audit['attribute']
        
        dp_status = "✅" if fm.get('demographic_parity_fair', False) else "⚠️"
        eo_status = "✅" if fm.get('equal_opportunity_fair', False) else "⚠️"
        eq_status = "✅" if fm.get('equalized_odds_fair', False) else "⚠️"
        auc_status = "✅" if fm.get('auc_fair', False) else "⚠️"
        
        print(f"\n{attr}:")
        print(f"   {dp_status} Demographic Parity Diff: {fm.get('demographic_parity_difference', 'N/A'):.4f}")
        print(f"   {eo_status} Equal Opportunity Diff:  {fm.get('equal_opportunity_difference', 'N/A'):.4f}")
        print(f"   {eq_status} Equalized Odds Diff:     {fm.get('equalized_odds_difference', 'N/A'):.4f}")
        print(f"   {auc_status} AUC Difference:          {fm.get('auc_difference', 'N/A'):.4f}")
        
        if not all([fm.get('demographic_parity_fair', True), 
                   fm.get('equal_opportunity_fair', True),
                   fm.get('auc_fair', True)]):
            all_fair = False
    
    # Overall assessment
    print("\n" + "=" * 60)
    if all_fair:
        print("✅ OVERALL: Model passes fairness thresholds across all attributes")
    else:
        print("⚠️ OVERALL: Some fairness metrics exceed thresholds - review recommended")
    print("=" * 60)
    
    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, 'fairness_audit.json')
    
    with open(output_path, 'w') as f:
        json.dump(audit_results, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")
    
    return audit_results

if __name__ == '__main__':
    run_fairness_audit()
