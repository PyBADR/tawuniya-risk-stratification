#!/usr/bin/env python
"""Generate SHAP plots and evaluation dashboard for the risk stratification model."""

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os

# Set matplotlib backend
import matplotlib
matplotlib.use('Agg')

def main():
    print("=" * 60)
    print("Tawuniya Risk Stratification - Model Evaluation")
    print("=" * 60)
    
    # Create output directory
    os.makedirs('outputs/figures', exist_ok=True)
    
    # Load model and data
    print("\n[1/5] Loading model and data...")
    model = joblib.load('models/xgboost_model_latest.pkl')
    scaler = joblib.load('models/scaler_latest.pkl')
    feature_names = joblib.load('models/feature_names_latest.pkl')
    
    df = pd.read_csv('data/processed/feature_matrix.csv')
    X = df[feature_names].values
    y = df['high_risk'].values
    
    print(f"  Features: {len(feature_names)}")
    print(f"  Samples: {len(X)}")
    
    # Load metadata
    with open('models/model_metadata_latest.json', 'r') as f:
        metadata = json.load(f)
    metrics = metadata.get('metrics', {})
    
    # Generate predictions
    print("\n[2/5] Generating predictions...")
    y_pred_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Try to import SHAP
    print("\n[3/5] Generating SHAP plots...")
    try:
        import shap
        
        # Use subset for SHAP (faster)
        X_sample = X[:500]
        
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # SHAP Summary Plot
        plt.figure(figsize=(12, 10))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig('outputs/figures/shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: outputs/figures/shap_summary.png")
        
        # SHAP Importance Bar Plot
        plt.figure(figsize=(12, 10))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type='bar', show=False)
        plt.tight_layout()
        plt.savefig('outputs/figures/shap_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: outputs/figures/shap_importance.png")
        
    except ImportError:
        print("  SHAP not available, using feature importance from model...")
        
        # Use built-in feature importance
        importance = model.feature_importances_
        indices = np.argsort(importance)[::-1][:20]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(indices)), importance[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.title('Top 20 Feature Importance (XGBoost)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('outputs/figures/shap_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: outputs/figures/shap_importance.png")
    
    # Generate Evaluation Dashboard
    print("\n[4/5] Generating evaluation dashboard...")
    from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
    from sklearn.calibration import calibration_curve
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y, y_pred_proba)
    axes[0, 0].plot(fpr, tpr, 'b-', linewidth=2, label=f'XGBoost (AUC = {metrics.get("auc_roc", 0):.3f})')
    axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Random')
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('ROC Curve')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y, y_pred_proba)
    axes[0, 1].plot(recall, precision, 'g-', linewidth=2, label=f'XGBoost (AUC-PR = {metrics.get("auc_pr", 0):.3f})')
    axes[0, 1].set_xlabel('Recall')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Precision-Recall Curve')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # 3. Confusion Matrix
    cm = confusion_matrix(y, y_pred)
    im = axes[0, 2].imshow(cm, cmap='Blues')
    axes[0, 2].set_xticks([0, 1])
    axes[0, 2].set_yticks([0, 1])
    axes[0, 2].set_xticklabels(['Low Risk', 'High Risk'])
    axes[0, 2].set_yticklabels(['Low Risk', 'High Risk'])
    axes[0, 2].set_xlabel('Predicted')
    axes[0, 2].set_ylabel('Actual')
    axes[0, 2].set_title('Confusion Matrix')
    for i in range(2):
        for j in range(2):
            axes[0, 2].text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=14)
    
    # 4. Calibration Curve
    try:
        fraction_of_positives, mean_predicted_value = calibration_curve(y, y_pred_proba, n_bins=10)
        axes[1, 0].plot(mean_predicted_value, fraction_of_positives, 's-', label='XGBoost')
        axes[1, 0].plot([0, 1], [0, 1], 'k--', label='Perfect')
        axes[1, 0].set_xlabel('Mean Predicted Probability')
        axes[1, 0].set_ylabel('Fraction of Positives')
        axes[1, 0].set_title('Calibration Curve')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
    except Exception as e:
        axes[1, 0].text(0.5, 0.5, f'Calibration Error:\n{str(e)[:50]}', ha='center', va='center')
    
    # 5. Score Distribution
    axes[1, 1].hist(y_pred_proba[y == 0], bins=50, alpha=0.5, label='Low Risk', color='green')
    axes[1, 1].hist(y_pred_proba[y == 1], bins=50, alpha=0.5, label='High Risk', color='red')
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Score Distribution by Class')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    # 6. Metrics Summary
    axes[1, 2].axis('off')
    metrics_text = f"""
    Model Performance Summary
    ========================
    
    AUC-ROC:     {metrics.get('auc_roc', 0):.4f}
    AUC-PR:      {metrics.get('auc_pr', 0):.4f}
    Accuracy:    {metrics.get('accuracy', 0):.4f}
    Precision:   {metrics.get('precision', 0):.4f}
    Recall:      {metrics.get('recall', 0):.4f}
    F1 Score:    {metrics.get('f1', 0):.4f}
    Specificity: {metrics.get('specificity', 0):.4f}
    
    Confusion Matrix:
    TP: {metrics.get('true_positives', 0):,}  FP: {metrics.get('false_positives', 0):,}
    FN: {metrics.get('false_negatives', 0):,}  TN: {metrics.get('true_negatives', 0):,}
    
    Top 10% Capture: {metrics.get('top_10_pct_capture', 0):.4f}
    """
    axes[1, 2].text(0.1, 0.9, metrics_text, transform=axes[1, 2].transAxes, 
                    fontsize=12, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Tawuniya Risk Stratification - Model Evaluation Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/figures/evaluation_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: outputs/figures/evaluation_dashboard.png")
    
    # Save metrics to JSON
    print("\n[5/5] Saving evaluation report...")
    eval_report = {
        'model_type': 'XGBoost',
        'timestamp': metadata.get('timestamp', 'unknown'),
        'metrics': metrics,
        'feature_count': len(feature_names),
        'sample_count': len(X),
        'positive_rate': float(y.mean()),
    }
    
    with open('outputs/reports/evaluation_report.json', 'w') as f:
        json.dump(eval_report, f, indent=2)
    print("  Saved: outputs/reports/evaluation_report.json")
    
    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)

if __name__ == '__main__':
    main()
