"""
MarketingAgent - Main Entry Point

An open-source proof-of-concept for autonomous marketing campaign execution
using the ReAct (Reason + Act) framework.

Usage:
    python main.py --mode demo       # Run interactive demo
    python main.py --mode benchmark  # Run MAB benchmark
    python main.py --mode api        # Start REST API server
"""
import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from agent import MarketingAgent
from data import DataLoader, prepare_datasets
from evaluation import MABBenchmark


# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


def run_demo():
    """Run an interactive demo of MarketingAgent"""

    print("\n" + "="*60)
    print("MARKETINGAGENT INTERACTIVE DEMO")
    print("="*60)

    # Check for API key
    if not config.OPENAI_API_KEY:
        print("\nERROR: OPENAI_API_KEY not set.")
        print("Please set it in your environment or .env file.")
        return

    # Initialize agent
    print("\nInitializing MarketingAgent...")
    agent = MarketingAgent(verbose=True)

    # Load sample data
    print("\nLoading datasets...")
    try:
        loader = DataLoader()
        telco_df = loader.load_telco_churn()
        retail_df = loader.load_uci_retail()
        loader.load_to_database(retail_df, telco_df)
        print(f"Loaded {len(telco_df)} telco customers, {len(retail_df)} retail transactions")

        # Train churn model
        print("\nTraining churn prediction model...")
        from tools import ChurnPredictionTool
        churn_tool = ChurnPredictionTool()
        train_metrics = churn_tool.train(telco_df)
        print(f"Churn model trained - AUC: {train_metrics['auc']:.3f}")
    except Exception as e:
        print(f"Warning: Could not load datasets: {e}")
        print("Continuing without data...")

    # Demo objectives
    demo_objectives = [
        "Identify customers at high risk of churning and recommend a retention strategy.",
        "Segment customers using RFM analysis and describe each segment.",
        "Design a re-engagement campaign for customers who haven't purchased in 90 days.",
    ]

    print("\n" + "-"*60)
    print("DEMO OBJECTIVES:")
    for i, obj in enumerate(demo_objectives, 1):
        print(f"  {i}. {obj}")
    print("-"*60)

    while True:
        print("\nOptions:")
        print("  1-3: Run demo objective")
        print("  c: Enter custom objective")
        print("  q: Quit")

        choice = input("\nYour choice: ").strip().lower()

        if choice == 'q':
            print("\nGoodbye!")
            break
        elif choice == 'c':
            objective = input("\nEnter your objective: ").strip()
            if objective:
                print("\n" + "="*60)
                result = agent.run(objective)
                print("\n" + "="*60)
                print(f"Success: {result['success']}")
                print(f"Steps: {result['steps']}")
        elif choice in ['1', '2', '3']:
            idx = int(choice) - 1
            print("\n" + "="*60)
            result = agent.run(demo_objectives[idx])
            print("\n" + "="*60)
            print(f"Success: {result['success']}")
            print(f"Steps: {result['steps']}")
        else:
            print("Invalid choice. Please try again.")


def run_benchmark(categories: list = None, n_runs: int = 1):
    """Run the MAB benchmark"""

    print("\n" + "="*60)
    print("MARKETING AGENT BENCHMARK (MAB)")
    print("="*60)

    # Check for API key
    if not config.OPENAI_API_KEY:
        print("\nERROR: OPENAI_API_KEY not set.")
        return

    # Initialize agent
    print("\nInitializing MarketingAgent...")
    agent = MarketingAgent(verbose=True)

    # Load data
    print("\nLoading datasets...")
    try:
        loader = DataLoader()
        telco_df = loader.load_telco_churn()
        retail_df = loader.load_uci_retail()
        loader.load_to_database(retail_df, telco_df)

        # Train churn model
        print("\nTraining churn prediction model...")
        from tools import ChurnPredictionTool
        churn_tool = ChurnPredictionTool()
        train_metrics = churn_tool.train(telco_df)
        print(f"Churn model AUC: {train_metrics['auc']:.3f}")

    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Initialize benchmark
    benchmark = MABBenchmark(agent, verbose=True)

    # Run benchmark
    context = {
        'telco_df': telco_df,
        'retail_df': retail_df
    }

    metrics = benchmark.run_benchmark(
        categories=categories,
        context=context,
        n_runs=n_runs
    )

    # Print summary
    benchmark.print_summary()

    # Generate report
    from evaluation.metrics import generate_evaluation_report
    report = generate_evaluation_report(
        [r.to_dict() for r in benchmark.results],
        metrics
    )
    print("\n" + report)

    return metrics


def run_api():
    """Start the REST API server"""

    print("\n" + "="*60)
    print("MARKETINGAGENT API SERVER")
    print("="*60)

    try:
        import uvicorn
        from api.server import app

        print("\nStarting server on http://localhost:8000")
        print("API docs available at http://localhost:8000/docs")

        uvicorn.run(app, host="0.0.0.0", port=8000)

    except ImportError:
        print("\nERROR: API dependencies not installed.")
        print("Run: pip install fastapi uvicorn")


def main():
    parser = argparse.ArgumentParser(
        description="MarketingAgent - Autonomous Marketing Campaign Execution"
    )
    parser.add_argument(
        '--mode',
        choices=['demo', 'benchmark', 'api', 'prepare-data'],
        default='demo',
        help='Run mode (default: demo)'
    )
    parser.add_argument(
        '--categories',
        nargs='+',
        choices=['customer_analytics', 'churn_prevention', 'campaign_design', 'budget_optimization'],
        help='Benchmark categories to run'
    )
    parser.add_argument(
        '--runs',
        type=int,
        default=1,
        help='Number of benchmark runs per task'
    )

    args = parser.parse_args()

    if args.mode == 'demo':
        run_demo()
    elif args.mode == 'benchmark':
        run_benchmark(args.categories, args.runs)
    elif args.mode == 'api':
        run_api()
    elif args.mode == 'prepare-data':
        prepare_datasets()


if __name__ == "__main__":
    main()
