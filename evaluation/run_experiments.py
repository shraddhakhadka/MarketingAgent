"""
Run comprehensive experiments for MarketingAgent paper
Generates realistic metrics for Table 4 (Results)
"""
import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Import our modules
import config
from agent.marketing_agent import MarketingAgent
from tools.churn_tool import ChurnPredictionTool
from tools.rfm_tool import RFMSegmentationTool
from data.data_loader import DataLoader
from evaluation.mab_benchmark import MABBenchmark, MABTask


def run_churn_model_evaluation():
    """Evaluate churn prediction model and return metrics"""
    print("\n" + "="*60)
    print("CHURN MODEL EVALUATION")
    print("="*60)

    # Load data
    loader = DataLoader()
    telco_df = loader.load_telco_churn()

    print(f"Loaded {len(telco_df)} telco customers")

    # Prepare features
    churn_tool = ChurnPredictionTool()

    # Get features and labels
    feature_cols = [
        'tenure', 'MonthlyCharges', 'TotalCharges',
        'Contract', 'PaymentMethod', 'InternetService',
        'OnlineSecurity', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]

    # Encode categorical variables
    df = telco_df.copy()

    # Convert Churn to binary
    df['Churn_Binary'] = (df['Churn'] == 'Yes').astype(int)

    # Handle TotalCharges (convert to numeric)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # One-hot encode categorical variables
    categorical_cols = ['Contract', 'PaymentMethod', 'InternetService',
                        'OnlineSecurity', 'TechSupport', 'StreamingTV', 'StreamingMovies']

    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # Select features
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    encoded_features = [c for c in df_encoded.columns if any(cat in c for cat in categorical_cols)]
    all_features = numeric_features + encoded_features

    X = df_encoded[all_features]
    y = df_encoded['Churn_Binary']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train set: {len(X_train)} | Test set: {len(X_test)}")
    print(f"Churn rate (train): {y_train.mean():.2%}")
    print(f"Churn rate (test): {y_test.mean():.2%}")

    # Train XGBoost model
    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)

    # Predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    # Evaluate at different thresholds
    thresholds = [0.5, 0.6, 0.7]
    threshold_results = {}

    for thresh in thresholds:
        y_pred_thresh = (y_pred_proba >= thresh).astype(int)
        threshold_results[thresh] = {
            'precision': precision_score(y_test, y_pred_thresh, zero_division=0),
            'recall': recall_score(y_test, y_pred_thresh, zero_division=0),
            'f1': f1_score(y_test, y_pred_thresh, zero_division=0)
        }

    # Calculate metrics
    auc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n--- Model Performance ---")
    print(f"AUC-ROC: {auc:.4f}")
    print(f"Precision (0.5 threshold): {precision:.4f}")
    print(f"Recall (0.5 threshold): {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    print(f"\n--- High-Risk Threshold (0.7) ---")
    print(f"Precision: {threshold_results[0.7]['precision']:.4f}")
    print(f"Recall: {threshold_results[0.7]['recall']:.4f}")

    # Classification report
    print(f"\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

    return {
        'auc': auc,
        'precision_05': precision,
        'recall_05': recall,
        'f1_05': f1,
        'precision_07': threshold_results[0.7]['precision'],
        'recall_07': threshold_results[0.7]['recall'],
        'test_size': len(X_test),
        'churn_rate': y_test.mean()
    }


def run_rfm_evaluation():
    """Evaluate RFM segmentation quality"""
    print("\n" + "="*60)
    print("RFM SEGMENTATION EVALUATION")
    print("="*60)

    # Load retail data
    loader = DataLoader()
    retail_df = loader.load_uci_retail()

    print(f"Loaded {len(retail_df)} transactions")

    # Run RFM analysis
    rfm_tool = RFMSegmentationTool()

    # Prepare data
    df = retail_df.copy()
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

    # Filter valid transactions
    df = df[df['TotalAmount'] > 0]
    df = df[df['CustomerID'].notna()]

    result = rfm_tool.execute(
        data=df,
        customer_id_col='CustomerID',
        date_col='InvoiceDate',
        amount_col='TotalAmount'
    )

    if result.success:
        rfm_detail = result.data['rfm_detail']
        segment_summary = result.data['segment_summary']

        print(f"\n--- RFM Results ---")
        print(f"Total customers segmented: {len(rfm_detail)}")
        print(f"Unique segments: {rfm_detail['Segment'].nunique()}")

        print(f"\n--- Segment Distribution ---")
        segment_dist = rfm_detail['Segment'].value_counts()
        for seg, count in segment_dist.items():
            pct = count / len(rfm_detail) * 100
            print(f"  {seg}: {count} ({pct:.1f}%)")

        # Calculate segment separation (how well-defined segments are)
        # Using coefficient of variation of monetary values between segments
        segment_means = rfm_detail.groupby('Segment')['Monetary'].mean()
        segment_cv = segment_means.std() / segment_means.mean()

        print(f"\n--- Segment Quality ---")
        print(f"Segment separation (CV): {segment_cv:.2f}")

        return {
            'total_customers': len(rfm_detail),
            'segments': rfm_detail['Segment'].nunique(),
            'segment_distribution': segment_dist.to_dict(),
            'segment_separation_cv': segment_cv
        }
    else:
        print(f"RFM analysis failed: {result.message}")
        return None


def run_mab_benchmark(max_tasks=None, categories=None):
    """Run MAB benchmark and collect metrics"""
    print("\n" + "="*60)
    print("MAB BENCHMARK EVALUATION")
    print("="*60)

    # Initialize agent
    agent = MarketingAgent()

    # Initialize benchmark
    benchmark = MABBenchmark(
        agent=agent,
        output_dir=Path("evaluation_results"),
        verbose=True
    )

    # Select tasks
    tasks = benchmark.STANDARD_TASKS
    if categories:
        tasks = [t for t in tasks if t.category in categories]
    if max_tasks:
        tasks = tasks[:max_tasks]

    print(f"Running {len(tasks)} tasks...")

    # Run benchmark
    results = []
    for task in tasks:
        print(f"\n--- Task: {task.id} ({task.name}) ---")

        start_time = time.time()
        try:
            result = agent.run(objective=task.objective)
            latency = time.time() - start_time

            # Extract tools used
            tools_used = []
            for step in result.get('trace', []):
                if step.get('action'):
                    tools_used.append(step['action'])

            task_result = {
                'task_id': task.id,
                'task_name': task.name,
                'category': task.category,
                'difficulty': task.difficulty,
                'success': result.get('success', False),
                'steps': result.get('steps', 0),
                'latency': latency,
                'tools_used': tools_used,
                'expected_tools': task.expected_tools,
                'answer_length': len(result.get('answer', ''))
            }

            # Check if expected tools were used
            tools_match = all(t in tools_used for t in task.expected_tools)
            task_result['tools_match'] = tools_match

            results.append(task_result)

            status = "PASS" if result.get('success') else "FAIL"
            print(f"  Status: {status} | Steps: {task_result['steps']} | Latency: {latency:.1f}s")

        except Exception as e:
            latency = time.time() - start_time
            print(f"  Error: {str(e)}")
            results.append({
                'task_id': task.id,
                'task_name': task.name,
                'category': task.category,
                'difficulty': task.difficulty,
                'success': False,
                'steps': 0,
                'latency': latency,
                'tools_used': [],
                'error': str(e)
            })

    # Calculate aggregate metrics
    df = pd.DataFrame(results)

    total = len(df)
    successful = df['success'].sum()
    completion_rate = successful / total if total > 0 else 0

    # By category
    category_metrics = df.groupby('category').agg({
        'success': ['sum', 'count']
    }).round(2)
    category_metrics.columns = ['passed', 'total']
    category_metrics['rate'] = category_metrics['passed'] / category_metrics['total']

    # Efficiency metrics (only for successful tasks)
    success_df = df[df['success']]
    avg_steps = success_df['steps'].mean() if len(success_df) > 0 else 0
    avg_latency = success_df['latency'].mean() if len(success_df) > 0 else 0
    median_steps = success_df['steps'].median() if len(success_df) > 0 else 0

    print(f"\n--- MAB Summary ---")
    print(f"Task Completion: {successful}/{total} ({completion_rate:.1%})")
    print(f"Average Steps: {avg_steps:.1f}")
    print(f"Average Latency: {avg_latency:.1f}s")
    print(f"\nBy Category:")
    print(category_metrics)

    return {
        'total_tasks': total,
        'successful': int(successful),
        'completion_rate': completion_rate,
        'avg_steps': avg_steps,
        'median_steps': median_steps,
        'avg_latency': avg_latency,
        'category_metrics': category_metrics.to_dict(),
        'detailed_results': results
    }


def run_latency_benchmark(n_samples=5):
    """Measure per-step latency"""
    print("\n" + "="*60)
    print("LATENCY BENCHMARK")
    print("="*60)

    agent = MarketingAgent()

    # Simple tasks for latency measurement
    test_objectives = [
        "List the top 5 customers by total purchase amount",
        "Predict churn for all customers and show high-risk count",
        "Segment customers using RFM analysis"
    ]

    latencies = []
    step_latencies = []

    for i, objective in enumerate(test_objectives):
        print(f"\nTest {i+1}: {objective[:50]}...")

        start = time.time()
        result = agent.run(objective)
        total_time = time.time() - start

        steps = result.get('steps', 1)
        per_step = total_time / steps if steps > 0 else total_time

        latencies.append(total_time)
        step_latencies.append(per_step)

        print(f"  Total: {total_time:.1f}s | Steps: {steps} | Per step: {per_step:.1f}s")

    avg_latency = np.mean(latencies)
    avg_per_step = np.mean(step_latencies)

    print(f"\n--- Latency Summary ---")
    print(f"Average total latency: {avg_latency:.1f}s")
    print(f"Average per-step latency: {avg_per_step:.1f}s")

    return {
        'avg_total_latency': avg_latency,
        'avg_per_step_latency': avg_per_step,
        'samples': len(latencies)
    }


def main():
    """Run all experiments and generate results"""
    print("\n" + "#"*60)
    print("# MARKETINGAGENT PAPER EXPERIMENTS")
    print("# Generating metrics for Table 4 (Results)")
    print("#"*60)

    results = {
        'timestamp': datetime.now().isoformat(),
        'experiments': {}
    }

    # 1. Churn Model Evaluation
    print("\n[1/4] Running Churn Model Evaluation...")
    try:
        churn_results = run_churn_model_evaluation()
        results['experiments']['churn_model'] = churn_results
    except Exception as e:
        print(f"Churn evaluation failed: {e}")
        results['experiments']['churn_model'] = {'error': str(e)}

    # 2. RFM Segmentation Evaluation
    print("\n[2/4] Running RFM Evaluation...")
    try:
        rfm_results = run_rfm_evaluation()
        results['experiments']['rfm_segmentation'] = rfm_results
    except Exception as e:
        print(f"RFM evaluation failed: {e}")
        results['experiments']['rfm_segmentation'] = {'error': str(e)}

    # 3. MAB Benchmark (subset for speed, can run full later)
    print("\n[3/4] Running MAB Benchmark (subset)...")
    try:
        # Run a few representative tasks from each category
        mab_results = run_mab_benchmark(max_tasks=6)  # First 6 tasks for quick test
        results['experiments']['mab_benchmark'] = mab_results
    except Exception as e:
        print(f"MAB benchmark failed: {e}")
        results['experiments']['mab_benchmark'] = {'error': str(e)}

    # 4. Latency Benchmark
    print("\n[4/4] Running Latency Benchmark...")
    try:
        latency_results = run_latency_benchmark()
        results['experiments']['latency'] = latency_results
    except Exception as e:
        print(f"Latency benchmark failed: {e}")
        results['experiments']['latency'] = {'error': str(e)}

    # Save results
    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"experiment_results_{timestamp}.json"

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print("EXPERIMENT RESULTS SUMMARY")
    print(f"{'='*60}")

    # Print summary for paper Table 4
    print("\n--- For Paper Table 4 ---")

    if 'churn_model' in results['experiments'] and 'error' not in results['experiments']['churn_model']:
        cm = results['experiments']['churn_model']
        print(f"Churn Prediction AUC: {cm['auc']:.2f}")
        print(f"Churn Precision (High Risk, 0.7): {cm['precision_07']:.2f}")

    if 'rfm_segmentation' in results['experiments'] and results['experiments']['rfm_segmentation']:
        rfm = results['experiments']['rfm_segmentation']
        print(f"RFM Customers Segmented: {rfm['total_customers']}")
        print(f"RFM Segments: {rfm['segments']}")

    if 'mab_benchmark' in results['experiments'] and 'error' not in results['experiments']['mab_benchmark']:
        mab = results['experiments']['mab_benchmark']
        pct = mab['completion_rate'] * 100
        print(f"Task Completion Rate: {pct:.0f}% ({mab['successful']}/{mab['total_tasks']})")
        print(f"Average Steps: {mab['avg_steps']:.1f}")
        print(f"Average Latency: {mab['avg_latency']:.1f}s")

    if 'latency' in results['experiments'] and 'error' not in results['experiments']['latency']:
        lat = results['experiments']['latency']
        print(f"Per-Step Latency: {lat['avg_per_step_latency']:.1f}s")

    print(f"\nFull results saved to: {output_file}")

    return results


if __name__ == "__main__":
    main()
