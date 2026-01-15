"""
Experiment Runner for MarketingAgent Paper

This script runs the full experimental evaluation described in the paper
and generates results for Tables 4 and 5.

Usage:
    python run_experiments.py --full        # Run all experiments
    python run_experiments.py --quick       # Quick test run
    python run_experiments.py --churn-only  # Only churn model evaluation
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from agent import MarketingAgent
from data import DataLoader
from tools import ChurnPredictionTool, RFMSegmentationTool
from evaluation import MABBenchmark, calculate_metrics


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Runs and records experiments for the paper"""

    def __init__(self, output_dir: str = "experiment_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def run_churn_model_evaluation(self, telco_df: pd.DataFrame) -> dict:
        """
        Evaluate the churn prediction model.

        Corresponds to Table 4 row: "Churn Prediction AUC: 0.84"
        """
        logger.info("Running churn model evaluation...")

        churn_tool = ChurnPredictionTool()

        # Train with 80/20 split
        metrics = churn_tool.train(
            telco_df,
            target_col='Churn',
            test_size=0.2,
            random_state=42
        )

        results = {
            'auc': metrics['auc'],
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'train_size': metrics['train_size'],
            'test_size': metrics['test_size'],
            'confusion_matrix': metrics['confusion_matrix']
        }

        logger.info(f"Churn Model AUC: {results['auc']:.4f}")
        return results

    def run_rfm_evaluation(self, retail_df: pd.DataFrame) -> dict:
        """
        Evaluate RFM segmentation quality.

        Compares automated RFM to a baseline implementation.
        """
        logger.info("Running RFM segmentation evaluation...")

        rfm_tool = RFMSegmentationTool()

        # Create transaction data with required columns
        tx_data = retail_df[['CustomerID', 'InvoiceDate', 'TotalAmount']].copy()

        # Run automated RFM
        result = rfm_tool.execute(
            data=tx_data,
            customer_id_col='CustomerID',
            date_col='InvoiceDate',
            amount_col='TotalAmount'
        )

        if not result.success:
            logger.error(f"RFM segmentation failed: {result.message}")
            return {'error': result.message}

        rfm_auto = result.data['rfm_detail']
        segment_summary = result.data['segment_summary']

        # Calculate manual baseline for comparison
        rfm_manual = self._calculate_manual_rfm(tx_data)

        # Calculate agreement
        merged = rfm_auto.merge(
            rfm_manual,
            on='CustomerID',
            suffixes=('_auto', '_manual')
        )

        if len(merged) > 0:
            # R, F, M score agreement
            r_agreement = (merged['R_Score_auto'] == merged['R_Score_manual']).mean()
            f_agreement = (merged['F_Score_auto'] == merged['F_Score_manual']).mean()
            m_agreement = (merged['M_Score_auto'] == merged['M_Score_manual']).mean()

            # Segment agreement
            segment_agreement = (merged['Segment_auto'] == merged['Segment_manual']).mean()

            results = {
                'total_customers': len(rfm_auto),
                'segments': rfm_auto['Segment'].nunique(),
                'r_score_agreement': r_agreement,
                'f_score_agreement': f_agreement,
                'm_score_agreement': m_agreement,
                'segment_agreement': segment_agreement,
                'segment_distribution': rfm_auto['Segment'].value_counts().to_dict()
            }
        else:
            results = {
                'total_customers': len(rfm_auto),
                'segments': rfm_auto['Segment'].nunique(),
                'segment_distribution': rfm_auto['Segment'].value_counts().to_dict()
            }

        logger.info(f"RFM Segmentation: {results['total_customers']} customers, {results['segments']} segments")
        return results

    def _calculate_manual_rfm(self, tx_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate manual baseline RFM for comparison"""

        reference_date = tx_data['InvoiceDate'].max() + pd.Timedelta(days=1)

        rfm = tx_data.groupby('CustomerID').agg({
            'InvoiceDate': lambda x: (reference_date - x.max()).days,
            'CustomerID': 'count',
            'TotalAmount': 'sum'
        })

        rfm.columns = ['Recency', 'Frequency', 'Monetary']
        rfm = rfm.reset_index()

        # Assign scores using quantiles
        rfm['R_Score'] = pd.qcut(rfm['Recency'].rank(method='first'), 5, labels=[5,4,3,2,1]).astype(int)
        rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
        rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)

        # Simple segment assignment
        def get_segment(row):
            r, f, m = row['R_Score'], row['F_Score'], row['M_Score']
            if r >= 4 and f >= 4 and m >= 4:
                return 'Champions'
            elif r >= 3 and f >= 3:
                return 'Loyal Customers'
            elif r >= 4 and f <= 2:
                return 'Recent Customers'
            elif r <= 2 and f >= 3:
                return 'At Risk'
            elif r <= 2 and f <= 2:
                return 'Hibernating'
            else:
                return 'Needs Attention'

        rfm['Segment'] = rfm.apply(get_segment, axis=1)
        return rfm

    def run_mab_benchmark(
        self,
        agent: MarketingAgent,
        context: dict,
        n_runs: int = 3
    ) -> dict:
        """
        Run the full MAB benchmark.

        Corresponds to Table 4: MarketingAgent Evaluation Results
        """
        logger.info(f"Running MAB benchmark ({n_runs} runs per task)...")

        benchmark = MABBenchmark(
            agent=agent,
            output_dir=self.output_dir,
            verbose=True
        )

        metrics = benchmark.run_benchmark(
            context=context,
            n_runs=n_runs
        )

        # Calculate additional metrics
        all_results = benchmark.results

        # Task completion rate
        total = len(all_results)
        passed = sum(1 for r in all_results if r.success)
        completion_rate = passed / total if total > 0 else 0

        # Average steps
        successful_results = [r for r in all_results if r.success]
        avg_steps = np.mean([r.steps for r in successful_results]) if successful_results else 0

        # Average latency
        avg_latency = np.mean([r.latency_seconds for r in successful_results]) if successful_results else 0

        results = {
            'task_completion_rate': completion_rate,
            'tasks_passed': passed,
            'tasks_total': total,
            'avg_steps': avg_steps,
            'avg_latency_seconds': avg_latency,
            'by_category': metrics.get('task_completion', {}).get('by_category', {}),
            'tool_usage': metrics.get('tool_usage', {})
        }

        logger.info(f"MAB Benchmark: {passed}/{total} tasks passed ({completion_rate:.1%})")
        return results

    def run_all_experiments(
        self,
        quick_mode: bool = False
    ) -> dict:
        """Run all experiments and compile results"""

        logger.info("="*60)
        logger.info("STARTING EXPERIMENTAL EVALUATION")
        logger.info("="*60)

        # Load data
        logger.info("\nLoading datasets...")
        loader = DataLoader()

        try:
            telco_df = loader.load_telco_churn()
            retail_df = loader.load_uci_retail()
            loader.load_to_database(retail_df, telco_df)
            logger.info(f"Loaded {len(telco_df)} telco customers, {len(retail_df)} retail transactions")
        except Exception as e:
            logger.error(f"Failed to load datasets: {e}")
            raise

        # 1. Churn Model Evaluation
        logger.info("\n" + "="*40)
        logger.info("EXPERIMENT 1: Churn Model Evaluation")
        logger.info("="*40)
        self.results['churn_model'] = self.run_churn_model_evaluation(telco_df)

        # 2. RFM Segmentation Evaluation
        logger.info("\n" + "="*40)
        logger.info("EXPERIMENT 2: RFM Segmentation Evaluation")
        logger.info("="*40)
        self.results['rfm_segmentation'] = self.run_rfm_evaluation(retail_df)

        # 3. MAB Benchmark (if API key available)
        if config.OPENAI_API_KEY:
            logger.info("\n" + "="*40)
            logger.info("EXPERIMENT 3: MAB Benchmark")
            logger.info("="*40)

            agent = MarketingAgent(verbose=not quick_mode)

            # Prepare context with loaded data
            context = {
                'telco_df': telco_df,
                'retail_df': retail_df
            }

            n_runs = 1 if quick_mode else 3
            self.results['mab_benchmark'] = self.run_mab_benchmark(
                agent, context, n_runs
            )
        else:
            logger.warning("OPENAI_API_KEY not set, skipping MAB benchmark")
            self.results['mab_benchmark'] = {'skipped': True, 'reason': 'No API key'}

        # Save results
        self._save_results()

        # Print summary
        self._print_summary()

        return self.results

    def _save_results(self):
        """Save all results to JSON"""

        results_file = self.output_dir / f"experiment_results_{self.timestamp}.json"

        # Convert numpy types for JSON serialization
        def convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict()
            return obj

        serializable_results = json.loads(
            json.dumps(self.results, default=convert)
        )

        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        logger.info(f"\nResults saved to: {results_file}")

    def _print_summary(self):
        """Print experiment summary (Table 4 format)"""

        print("\n" + "="*60)
        print("EXPERIMENT RESULTS SUMMARY")
        print("="*60)

        print("\nTable 4: MarketingAgent Evaluation Results")
        print("-"*50)
        print(f"{'Metric':<35} {'Value':<15}")
        print("-"*50)

        # Churn model
        if 'churn_model' in self.results:
            cm = self.results['churn_model']
            print(f"{'Churn Prediction AUC':<35} {cm.get('auc', 'N/A'):.2f}")

        # RFM
        if 'rfm_segmentation' in self.results:
            rfm = self.results['rfm_segmentation']
            agreement = rfm.get('segment_agreement', rfm.get('r_score_agreement', 'N/A'))
            if isinstance(agreement, float):
                print(f"{'RFM Segmentation Agreement':<35} {agreement:.0%}")

        # MAB
        if 'mab_benchmark' in self.results and not self.results['mab_benchmark'].get('skipped'):
            mab = self.results['mab_benchmark']
            rate = mab.get('task_completion_rate', 0)
            passed = mab.get('tasks_passed', 0)
            total = mab.get('tasks_total', 0)
            print(f"{'Task Completion Rate':<35} {rate:.0%} ({passed}/{total})")
            print(f"{'Average Steps to Completion':<35} {mab.get('avg_steps', 0):.1f}")
            print(f"{'Average Latency (seconds)':<35} {mab.get('avg_latency_seconds', 0):.1f}")

        print("-"*50)
        print(f"\nTimestamp: {self.timestamp}")


def main():
    parser = argparse.ArgumentParser(
        description="Run experiments for MarketingAgent paper"
    )
    parser.add_argument(
        '--full',
        action='store_true',
        help='Run full experiments (3 runs per task)'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick test run (1 run per task)'
    )
    parser.add_argument(
        '--churn-only',
        action='store_true',
        help='Only run churn model evaluation'
    )
    parser.add_argument(
        '--output-dir',
        default='experiment_results',
        help='Output directory for results'
    )

    args = parser.parse_args()

    runner = ExperimentRunner(args.output_dir)

    if args.churn_only:
        # Just run churn evaluation
        loader = DataLoader()
        telco_df = loader.load_telco_churn()
        results = runner.run_churn_model_evaluation(telco_df)
        print(f"\nChurn Model AUC: {results['auc']:.4f}")
    else:
        # Run all experiments
        runner.run_all_experiments(quick_mode=args.quick)


if __name__ == "__main__":
    main()
