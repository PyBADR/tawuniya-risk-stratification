"""
Load Testing Script for Tawuniya Risk Stratification API

Tests API performance under concurrent load:
- Single prediction endpoint
- Health check endpoint
- Measures response times (p50, p95, p99)
- Reports throughput and error rates
"""

import requests
import time
import json
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os

# Configuration
API_BASE_URL = "http://localhost:8000"
NUM_REQUESTS = 100  # Total requests per endpoint
CONCURRENT_USERS = 10  # Concurrent threads
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                          'outputs', 'reports')

# Sample patient features for prediction
SAMPLE_FEATURES = {
    "age_numeric": 55,
    "is_senior": 0,
    "is_child": 0,
    "gender_male": 1,
    "nationality_saudi": 1,
    "enrollment_days": 1000,
    "num_claims": 12,
    "total_cost": 15000.50,
    "avg_cost": 1250.04,
    "std_cost": 500.0,
    "max_cost": 3500.0,
    "claims_per_month": 1.0,
    "cost_volatility": 0.4,
    "er_visits": 2,
    "inpatient_stays": 1,
    "days_since_last_claim": 30,
    "has_diabetes": 1,
    "has_hypertension": 1,
    "has_copd": 0,
    "has_asthma": 0,
    "has_heart_disease": 0,
    "has_ckd": 0,
    "has_cancer": 0,
    "has_stroke": 0,
    "chronic_disease_count": 2,
    "charlson_index": 2.0,
    "num_unique_medications": 3,
    "polypharmacy_flag": 0,
    "total_rx_cost": 2500.0,
    "num_fills": 10,
    "avg_days_supply": 30,
    "num_lab_tests": 15,
    "abnormal_lab_count": 3,
    "abnormal_lab_ratio": 0.2,
    "latest_hba1c": 7.2,
    "latest_glucose": 120.0,
    "latest_creatinine": 1.1
}

def make_health_request():
    """Make a health check request"""
    start_time = time.time()
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=10)
        elapsed = (time.time() - start_time) * 1000  # Convert to ms
        return {
            'success': response.status_code == 200,
            'status_code': response.status_code,
            'elapsed_ms': elapsed
        }
    except Exception as e:
        elapsed = (time.time() - start_time) * 1000
        return {
            'success': False,
            'status_code': 0,
            'elapsed_ms': elapsed,
            'error': str(e)
        }

def make_predict_request():
    """Make a prediction request"""
    start_time = time.time()
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json={"features": SAMPLE_FEATURES},
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        elapsed = (time.time() - start_time) * 1000  # Convert to ms
        return {
            'success': response.status_code == 200,
            'status_code': response.status_code,
            'elapsed_ms': elapsed
        }
    except Exception as e:
        elapsed = (time.time() - start_time) * 1000
        return {
            'success': False,
            'status_code': 0,
            'elapsed_ms': elapsed,
            'error': str(e)
        }

def run_load_test(request_func, name, num_requests, concurrent_users):
    """Run load test for a specific endpoint"""
    print(f"\n🔄 Testing: {name}")
    print(f"   Requests: {num_requests}, Concurrent users: {concurrent_users}")
    
    results = []
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=concurrent_users) as executor:
        futures = [executor.submit(request_func) for _ in range(num_requests)]
        
        for future in as_completed(futures):
            results.append(future.result())
    
    total_time = time.time() - start_time
    
    # Calculate metrics
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    response_times = [r['elapsed_ms'] for r in successful]
    
    if response_times:
        response_times.sort()
        p50 = response_times[int(len(response_times) * 0.50)]
        p95 = response_times[int(len(response_times) * 0.95)]
        p99 = response_times[int(len(response_times) * 0.99)]
        avg = statistics.mean(response_times)
        min_time = min(response_times)
        max_time = max(response_times)
    else:
        p50 = p95 = p99 = avg = min_time = max_time = 0
    
    throughput = num_requests / total_time if total_time > 0 else 0
    error_rate = len(failed) / num_requests * 100 if num_requests > 0 else 0
    
    metrics = {
        'endpoint': name,
        'total_requests': num_requests,
        'concurrent_users': concurrent_users,
        'successful_requests': len(successful),
        'failed_requests': len(failed),
        'error_rate_pct': round(error_rate, 2),
        'total_time_sec': round(total_time, 2),
        'throughput_rps': round(throughput, 2),
        'response_time_ms': {
            'min': round(min_time, 2),
            'avg': round(avg, 2),
            'p50': round(p50, 2),
            'p95': round(p95, 2),
            'p99': round(p99, 2),
            'max': round(max_time, 2)
        }
    }
    
    # Print results
    print(f"\n   ✅ Results for {name}:")
    print(f"      Success: {len(successful)}/{num_requests} ({100-error_rate:.1f}%)")
    print(f"      Throughput: {throughput:.1f} req/sec")
    print(f"      Response times (ms):")
    print(f"         Min: {min_time:.1f}, Avg: {avg:.1f}, Max: {max_time:.1f}")
    print(f"         p50: {p50:.1f}, p95: {p95:.1f}, p99: {p99:.1f}")
    
    # Check against targets
    if p95 < 100:
        print(f"      ✅ p95 ({p95:.1f}ms) < 100ms target")
    else:
        print(f"      ⚠️ p95 ({p95:.1f}ms) >= 100ms target")
    
    return metrics

def run_all_tests():
    """Run all load tests"""
    print("=" * 60)
    print("🚀 LOAD TEST - Tawuniya Risk Stratification API")
    print("=" * 60)
    print(f"   API: {API_BASE_URL}")
    print(f"   Timestamp: {datetime.now().isoformat()}")
    
    # Check API is available
    print("\n📡 Checking API availability...")
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("   ✅ API is available")
        else:
            print(f"   ❌ API returned status {response.status_code}")
            return
    except Exception as e:
        print(f"   ❌ API not available: {e}")
        return
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'api_url': API_BASE_URL,
        'tests': []
    }
    
    # Test 1: Health endpoint
    health_metrics = run_load_test(
        make_health_request, 
        "GET /health", 
        NUM_REQUESTS, 
        CONCURRENT_USERS
    )
    results['tests'].append(health_metrics)
    
    # Test 2: Predict endpoint
    predict_metrics = run_load_test(
        make_predict_request, 
        "POST /predict", 
        NUM_REQUESTS, 
        CONCURRENT_USERS
    )
    results['tests'].append(predict_metrics)
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 LOAD TEST SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test in results['tests']:
        p95 = test['response_time_ms']['p95']
        status = "✅ PASS" if p95 < 100 else "⚠️ REVIEW"
        if p95 >= 100:
            all_passed = False
        print(f"   {test['endpoint']}: p95={p95:.1f}ms, throughput={test['throughput_rps']:.1f} rps - {status}")
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ OVERALL: All endpoints meet p95 < 100ms target")
    else:
        print("⚠️ OVERALL: Some endpoints exceed p95 target - optimization recommended")
    print("=" * 60)
    
    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, 'load_test_results.json')
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")
    
    return results

if __name__ == '__main__':
    run_all_tests()
