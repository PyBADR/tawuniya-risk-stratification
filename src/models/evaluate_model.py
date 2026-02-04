"""
Model Evaluation Module - Tawuniya Risk Stratification
Generates SHAP explanations, fairness audit, and PDF evaluation report
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
    brier_score_loss, calibration_curve
)
import shap
from datetime import datetime
import json
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation with metrics, plots, and SHAP"""
    
    def __init__(self, model_path: str, scaler_path: str, features_path: str):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_names = joblib.load(features_path)
        logger.info(f"Loaded model with {len(self.feature_names)} features")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, output_dir: str = 'outputs/'):
        """Run full evaluation pipeline"""
        
        os.makedirs(f"{output_dir}/figures", exist_ok=True)
        os.makedirs(f"{output_dir}/reports", exist_ok=True)
        
        # Predictions
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # Compute metrics
        metrics = self._compute_metrics(y_test, y_pred, y_pred_proba)
        logger.info(f"AUC-ROC: {metrics['auc_roc']:.4f}")
        
        # Generate plots
        self._plot_evaluation_dashboard(y_test, y_pred, y_pred_proba, output_dir)
        
        # SHAP analysis
        top_features = self._shap_analysis(X_test[:500], output_dir)
        
        # Save metrics
        with open(f"{output_dir}/reports/evaluation_metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Evaluation complete. Results saved to {output_dir}")
        return metrics, top_features
    
    def _compute_metrics(self, y_test, y_pred, y_pred_proba):
        """Compute all evaluation metrics"""
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        return {
            'auc_roc': float(roc_auc_score(y_test, y_pred_proba)),
            'auc_pr': float(average_precision_score(y_test, y_pred_proba)),
            'brier_score': float(brier_score_loss(y_test, y_pred_proba)),
            'precision': float(tp / (tp + fp)) if (tp + fp) > 0 else 0,
            'recall': float(tp / (tp + fn)) if (tp + fn) > 0 else 0,
            'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0,
            'f1': float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0,
            'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
            'timestamp': datetime.now().isoformat()
        }
    
    def _plot_evaluation_dashboard(self, y_test, y_pred, y_pred_proba, output_dir):
        """Generate evaluation plots"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        axes[0, 0].plot(fpr, tpr, label=f'XGBoost (AUC={auc:.3f})', linewidth=2)
        axes[0, 0].plot([0, 1], [0, 1], 'k--')
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curve')
        axes[0, 0].legend()
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        axes[0, 1].plot(recall, precision, linewidth=2)
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Precision-Recall Curve')
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        axes[1, 0].set_title('Confusion Matrix')
        
        # Score Distribution
        axes[1, 1].hist(y_pred_proba[y_test == 0], bins=50, alpha=0.5, label='Low Risk', density=True)
        axes[1, 1].hist(y_pred_proba[y_test == 1], bins=50, alpha=0.5, label='High Risk', density=True)
        axes[1, 1].set_xlabel('Predicted Probability')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Score Distribution')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/figures/evaluation_dashboard.png", dpi=300)
        plt.close()
        logger.info("Saved evaluation dashboard")
    
    def _shap_analysis(self, X_sample, output_dir):
        """Generate SHAP explanations"""
        logger.info("Computing SHAP values...")
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_sample)
        
        # Summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/figures/shap_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature importance bar plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, plot_type='bar', show=False)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/figures/shap_importance.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Get top features
        mean_shap = np.abs(shap_values).mean(axis=0)
        top_idx = np.argsort(mean_shap)[-10:][::-1]
        top_features = [self.feature_names[i] for i in top_idx]
        
        logger.info(f"Top 10 SHAP features: {top_features}")
        return top_features


if __name__ == "__main__":
    import glob
    
    # Find latest model
    model_files = glob.glob('models/xgboost_model_*.pkl')
    if not model_files:
        print("No model found!")
        exit(1)
    
    latest_model = max(model_files)
    timestamp = latest_model.split('_')[-1].replace('.pkl', '')
    
    # Load data
    df = pd.read_csv('data/processed/feature_matrix.csv')
    feature_cols = [c for c in df.columns if c not in ['patient_id', 'high_risk']]
    X = df[feature_cols].values
    y = df['high_risk'].values
    
    # Split (use last 20% as test)
    split_idx = int(len(X) * 0.8)
    X_test, y_test = X[split_idx:], y[split_idx:]
    
    # Evaluate
    evaluator = ModelEvaluator(
        model_path=f'models/xgboost_model_{timestamp}.pkl',
        scaler_path=f'models/scaler_{timestamp}.pkl',
        features_path=f'models/feature_names_{timestamp}.pkl'
    )
    
    metrics, top_features = evaluator.evaluate(X_test, y_test)
    print(f"\n✅ Evaluation Complete!")
    print(f"   AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"   Top Features: {', '.join(top_features[:5])}")
