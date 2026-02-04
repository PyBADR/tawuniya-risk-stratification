"""
XGBoost Training Pipeline for Tawuniya Risk Stratification
Trains and evaluates XGBoost classifier for high-risk patient prediction
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
import joblib
import json
import yaml
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataPipeline:
    """Prepare data for model training"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.feature_names = None
    
    def prepare(self, feature_matrix: pd.DataFrame) -> Tuple:
        """Split and scale data"""
        logger.info("Preparing data for training...")
        
        # Separate features and target
        self.feature_names = [col for col in feature_matrix.columns 
                              if col not in ['patient_id', 'high_risk']]
        
        X = feature_matrix[self.feature_names].values
        y = feature_matrix['high_risk'].values
        
        logger.info(f"Features: {len(self.feature_names)}")
        logger.info(f"Samples: {len(X)}")
        logger.info(f"Positive class: {y.sum()} ({y.mean()*100:.1f}%)")
        
        # Train/Val/Test split (70/15/15)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, random_state=self.random_state, stratify=y
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=self.random_state, stratify=y_temp
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info(f"Train: {len(X_train)} ({y_train.mean()*100:.1f}% high-risk)")
        logger.info(f"Val:   {len(X_val)} ({y_val.mean()*100:.1f}% high-risk)")
        logger.info(f"Test:  {len(X_test)} ({y_test.mean()*100:.1f}% high-risk)")
        
        return (X_train_scaled, X_val_scaled, X_test_scaled,
                y_train, y_val, y_test,
                self.feature_names)


class XGBoostTrainer:
    """Train XGBoost classifier with best practices"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.model = None
        self.best_iteration = None
    
    def train(self, X_train, y_train, X_val, y_val) -> xgb.XGBClassifier:
        """Train with early stopping"""
        logger.info("Training XGBoost model...")
        
        # Calculate scale_pos_weight for class imbalance
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        logger.info(f"Scale pos weight: {scale_pos_weight:.2f}")
        
        # XGBoost parameters
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': self.config.get('max_depth', 6),
            'learning_rate': self.config.get('learning_rate', 0.1),
            'n_estimators': self.config.get('n_estimators', 200),
            'scale_pos_weight': scale_pos_weight,
            'subsample': self.config.get('subsample', 0.8),
            'colsample_bytree': self.config.get('colsample_bytree', 0.8),
            'min_child_weight': self.config.get('min_child_weight', 1),
            'gamma': self.config.get('gamma', 0),
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 1
        }
        
        logger.info(f"Parameters: {params}")
        
        # Create model
        self.model = xgb.XGBClassifier(**params)
        
        # Train with early stopping
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=True
        )
        
        self.best_iteration = self.model.best_iteration if hasattr(self.model, 'best_iteration') else params['n_estimators']
        
        # Get validation AUC
        y_val_pred = self.model.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, y_val_pred)
        
        logger.info(f"\n✅ Training complete!")
        logger.info(f"Best iteration: {self.best_iteration}")
        logger.info(f"Validation AUC: {val_auc:.4f}")
        
        return self.model


class ModelEvaluator:
    """Evaluate trained model"""
    
    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
    
    def evaluate(self, X_test, y_test) -> Dict:
        """Compute comprehensive metrics"""
        logger.info("Evaluating model on test set...")
        
        # Predictions
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # Metrics
        metrics = {}
        
        # Primary metrics
        metrics['auc_roc'] = float(roc_auc_score(y_test, y_pred_proba))
        metrics['auc_pr'] = float(average_precision_score(y_test, y_pred_proba))
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        metrics['precision'] = float(report['1']['precision'])
        metrics['recall'] = float(report['1']['recall'])
        metrics['f1'] = float(report['1']['f1-score'])
        metrics['accuracy'] = float(report['accuracy'])
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        metrics['specificity'] = float(tn / (tn + fp))
        metrics['sensitivity'] = float(tp / (tp + fn))
        
        # Top decile capture
        metrics['top_10_pct_capture'] = self._compute_top_decile_capture(y_test, y_pred_proba)
        
        # Log results
        logger.info(f"\n📊 Test Set Metrics:")
        logger.info(f"   AUC-ROC: {metrics['auc_roc']:.4f}")
        logger.info(f"   AUC-PR:  {metrics['auc_pr']:.4f}")
        logger.info(f"   Precision: {metrics['precision']:.4f}")
        logger.info(f"   Recall: {metrics['recall']:.4f}")
        logger.info(f"   F1 Score: {metrics['f1']:.4f}")
        logger.info(f"   Top 10% Capture: {metrics['top_10_pct_capture']:.4f}")
        
        return metrics
    
    def _compute_top_decile_capture(self, y_true, y_pred_proba) -> float:
        """What % of high-risk patients are in top 10% by score?"""
        df = pd.DataFrame({'true': y_true, 'score': y_pred_proba})
        threshold_90 = df['score'].quantile(0.90)
        top_10_pct = df[df['score'] >= threshold_90]
        capture_rate = top_10_pct['true'].sum() / df['true'].sum()
        return float(capture_rate)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance ranking"""
        importance = self.model.feature_importances_
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        return df


def save_model(model, scaler, feature_names, config, metrics, output_dir='models/'):
    """Save model with metadata"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save model
    model_path = output_dir / f'xgboost_model_{timestamp}.pkl'
    joblib.dump(model, model_path)
    
    # Save scaler
    scaler_path = output_dir / f'scaler_{timestamp}.pkl'
    joblib.dump(scaler, scaler_path)
    
    # Save feature names
    features_path = output_dir / f'feature_names_{timestamp}.pkl'
    joblib.dump(feature_names, features_path)
    
    # Save as "latest" for easy access
    joblib.dump(model, output_dir / 'xgboost_model_latest.pkl')
    joblib.dump(scaler, output_dir / 'scaler_latest.pkl')
    joblib.dump(feature_names, output_dir / 'feature_names_latest.pkl')
    
    # Save metadata
    metadata = {
        'model_type': 'XGBoost',
        'timestamp': timestamp,
        'config': config,
        'metrics': metrics,
        'feature_count': len(feature_names),
        'feature_names': feature_names
    }
    
    metadata_path = output_dir / f'model_metadata_{timestamp}.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Also save as latest
    with open(output_dir / 'model_metadata_latest.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"\n💾 Model saved:")
    logger.info(f"   Model: {model_path}")
    logger.info(f"   Scaler: {scaler_path}")
    logger.info(f"   Features: {features_path}")
    logger.info(f"   Metadata: {metadata_path}")
    
    return str(model_path)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config.get('xgboost', {})


def main():
    """Main training pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train XGBoost risk stratification model')
    parser.add_argument('--data', default='data/processed/feature_matrix.csv',
                        help='Path to feature matrix CSV')
    parser.add_argument('--config', default='configs/model_config.yaml',
                        help='Path to config YAML')
    parser.add_argument('--output', default='models/',
                        help='Output directory for model artifacts')
    args = parser.parse_args()
    
    print("="*60)
    print("🏥 Tawuniya Risk Stratification - XGBoost Training")
    print("="*60)
    
    # Load config
    try:
        config = load_config(args.config)
        logger.info(f"Loaded config from {args.config}")
    except FileNotFoundError:
        logger.warning(f"Config file not found, using defaults")
        config = {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'subsample': 0.8,
            'colsample_bytree': 0.8
        }
    
    # Load data
    logger.info(f"Loading data from {args.data}")
    feature_matrix = pd.read_csv(args.data)
    logger.info(f"Loaded {len(feature_matrix)} samples")
    
    # Prepare data
    pipeline = DataPipeline(random_state=42)
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = pipeline.prepare(feature_matrix)
    
    # Train model
    trainer = XGBoostTrainer(config)
    model = trainer.train(X_train, y_train, X_val, y_val)
    
    # Evaluate
    evaluator = ModelEvaluator(model, feature_names)
    metrics = evaluator.evaluate(X_test, y_test)
    
    # Feature importance
    importance_df = evaluator.get_feature_importance()
    logger.info(f"\n🔝 Top 10 Features:")
    for i, row in importance_df.head(10).iterrows():
        logger.info(f"   {row['feature']}: {row['importance']:.4f}")
    
    # Save importance
    importance_path = Path(args.output) / 'feature_importance.csv'
    importance_df.to_csv(importance_path, index=False)
    
    # Save model
    save_model(model, pipeline.scaler, feature_names, config, metrics, args.output)
    
    # Final summary
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE")
    print("="*60)
    print(f"   AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall: {metrics['recall']:.4f}")
    print(f"   Model saved to: {args.output}")
    
    # Check if target met
    if metrics['auc_roc'] >= 0.80:
        print("\n🎯 TARGET MET: AUC >= 0.80")
    else:
        print(f"\n⚠️ Target not met. AUC = {metrics['auc_roc']:.4f} < 0.80")
        print("   Consider hyperparameter tuning.")


if __name__ == '__main__':
    main()
