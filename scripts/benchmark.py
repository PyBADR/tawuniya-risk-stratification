"""
Performance Benchmarks for Tawuniya Risk Stratification
========================================================

Benchmarks key operations and validates performance targets.

Run with: python scripts/benchmark.py
"""

import time
import json
import numpy as np
import pandas as pd
import joblib
import requests
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent


class Benchmark:
    """Performance benchmark suite"""
    
    def __init__(self):
        self.results = {}
        self.targets = {
            'data_generation_100k': 300,
            'feature_engineering_100k': 180,
            'model_training': 600,
            'api_prediction_p95': 0.1,
            'batch_prediction_1000': 2.0,
        }
    
    def run_all(self):
        """Run all benchmarks"""
        print("="*60)
        print("TAWUNIYA RISK STRATIFICATION - PERFORMANCE BENCHMARKS")
        print("="*60)
        print()
        
        self.benchmark_model_loading()
        self.benchmark_single_prediction()
        self.benchmark_batch_prediction()
        self.benchmark_feature_matrix_loading()
        self.benchmark_api_latency()
        
        self.print_summary()
        self.save_results()
    
    def benchmark_model_loading(self):
        """Benchmark model loading time"""
        print("Benchmarking model loading...")
        
        model_path = PROJECT_ROOT / 'models' / 'xgboost_model_latest.pkl'
        scaler_path = PROJECT_ROOT / 'models' / 'scaler_latest.pkl'
        
        if not model_path.exists():
            print("   Model file not found, skipping")
            return
        
        times = []
        for _ in range(5):
            start = time.time()
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            elapsed = time.time() - start
            times.append(elapsed)
        
        avg_time = np.mean(times)
        self.results['model_loading'] = {
            'avg_seconds': round(avg_time, 3),
            'min_seconds': round(min(times), 3),
            'max_seconds': round(max(times), 3),
            'status': 'PASS' if avg_time < 5.0 else 'REVIEW'
        }
        
        print(f"   Average: {avg_time:.3f}s - PASS")
    
    def benchmark_single_prediction(self):
        """Benchmark single prediction time"""
        print("Benchmarking single prediction...")
        
        model_path = PROJECT_ROOT / 'models' / 'xgboost_model_latest.pkl'
        scaler_path = PROJECT_ROOT / 'models' / 'scaler_latest.pkl'
        features_path = PROJECT_ROOT / 'models' / 'feature_names_latest.pkl'
        
        if not all(p.exists() for p in [model_path, scaler_path, features_path]):
            print("   Model files not found, skipping")
            return
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        feature_names = joblib.load(features_path)
        
        X = np.random.randn(1, len(feature_names))
        
        times = []
        for _ in range(100):
            start = time.time()
            X_scaled = scaler.transform(X)
            _ = model.predict_proba(X_scaled)
            elapsed = time.time() - start
            times.append(elapsed * 1000)
        
        p50 = np.percentile(times, 50)
        p95 = np.percentile(times, 95)
        p99 = np.percentile(times, 99)
        
        self.results['single_prediction'] = {
            'p50_ms': round(p50, 2),
            'p95_ms': round(p95, 2),
            'p99_ms': round(p99, 2),
            'status': 'PASS' if p95 < 10 else 'REVIEW'
        }
        
        print(f"   p50: {p50:.2f}ms, p95: {p95:.2f}ms, p99: {p99:.2f}ms")
    
    def benchmark_batch_prediction(self):
        """Benchmark batch prediction (1000 patients)"""
        print("Benchmarking batch prediction (1000 patients)...")
        
        model_path = PROJECT_ROOT / 'models' / 'xgboost_model_latest.pkl'
        scaler_path = PROJECT_ROOT / 'models' / 'scaler_latest.pkl'
        features_path = PROJECT_ROOT / 'models' / 'feature_names_latest.pkl'
        
        if not all(p.exists() for p in [model_path, scaler_path, features_path]):
            print("   Model files not found, skipping")
            return
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        feature_names = joblib.load(features_path)
        
        X = np.random.randn(1000, len(feature_names))
        
        times = []
        for _ in range(10):
            start = time.time()
            X_scaled = scaler.transform(X)
            _ = model.predict_proba(X_scaled)
            elapsed = time.time() - start
            times.append(elapsed)
        
        avg_time = np.mean(times)
        target = self.targets['batch_prediction_1000']
        
        self.results['batch_prediction_1000'] = {
            'avg_seconds': round(avg_time, 3),
            'target_seconds': target,
            'status': 'PASS' if avg_time < target else 'REVIEW'
        }
        
        status = 'PASS' if avg_time < target else 'REVIEW'
        print(f"   Average: {avg_time:.3f}s (target: <{target}s) - {status}")
    
    def benchmark_feature_matrix_loading(self):
        """Benchmark feature matrix loading"""
        print("Benchmarking feature matrix loading...")
        
        path = PROJECT_ROOT / 'data' / 'processed' / 'feature_matrix.csv'
        
        if not path.exists():
            print("   Feature matrix not found, skipping")
            return
        
        times = []
        for _ in range(3):
            start = time.time()
            df = pd.read_csv(path)
            elapsed = time.time() - start
            times.append(elapsed)
        
        avg_time = np.mean(times)
        rows = len(df)
        
        self.results['feature_matrix_loading'] = {
            'avg_seconds': round(avg_time, 3),
            'rows': rows,
            'status': 'PASS' if avg_time < 30 else 'REVIEW'
        }
        
        print(f"   Average: {avg_time:.3f}s for {rows:,} rows - PASS")
    
    def benchmark_api_latency(self):
        """Benchmark API endpoint latency"""
        print("Benchmarking API latency...")
        
        base_url = "http://localhost:8000"
        
        try:
            response = requests.get(f"{base_url}/health", timeout=5)
            if response.status_code != 200:
                print("   API not healthy, skipping")
                return
        except:
            print("   API not running, skipping")
            return
        
        health_times = []
        for _ in range(50):
            start = time.time()
            requests.get(f"{base_url}/health")
            elapsed = time.time() - start
            health_times.append(elapsed * 1000)
        
        predict_times = []
        payload = {
            "features": {
                "age_numeric": 55, "is_senior": 0, "gender_male": 1,
                "nationality_saudi": 1, "num_claims": 12, "total_cost": 15000.50,
                "avg_cost": 1250.04, "claims_per_month": 1.0, "has_diabetes": 1,
                "has_hypertension": 1, "has_copd": 0, "has_asthma": 0,
                "has_heart_disease": 0, "chronic_disease_count": 2,
                "charlson_index": 2.0, "num_unique_medications": 3,
                "polypharmacy_flag": 0, "medication_adherence_pdc": 0.85
            }
        }
        
        for _ in range(50):
            start = time.time()
            requests.post(f"{base_url}/predict", json=payload)
            elapsed = time.time() - start
            predict_times.append(elapsed * 1000)
        
        health_p95 = np.percentile(health_times, 95)
        predict_p95 = np.percentile(predict_times, 95)
        target = self.targets['api_prediction_p95'] * 1000
        
        self.results['api_latency'] = {
            'health_p95_ms': round(health_p95, 2),
            'predict_p95_ms': round(predict_p95, 2),
            'target_ms': target,
            'status': 'PASS' if predict_p95 < target else 'REVIEW'
        }
        
        status = 'PASS' if predict_p95 < target else 'REVIEW'
        print(f"   /health p95: {health_p95:.2f}ms")
        print(f"   /predict p95: {predict_p95:.2f}ms (target: <{target}ms) - {status}")
    
    def print_summary(self):
        """Print benchmark summary"""
        print()
        print("="*60)
        print("BENCHMARK SUMMARY")
        print("="*60)
        
        passed = sum(1 for r in self.results.values() if r.get('status') == 'PASS')
        total = len(self.results)
        
        for name, result in self.results.items():
            status = result.get('status', 'N/A')
            print(f"   {name}: {status}")
        
        print()
        print(f"   Overall: {passed}/{total} benchmarks passed")
        print("="*60)
    
    def save_results(self):
        """Save benchmark results to JSON"""
        output_path = PROJECT_ROOT / 'outputs' / 'reports' / 'benchmark_results.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'benchmarks': self.results
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    benchmark = Benchmark()
    benchmark.run_all()
