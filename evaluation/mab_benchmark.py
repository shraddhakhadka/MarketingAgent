"""
Marketing Agent Benchmark (MAB) Framework

A standardized evaluation framework for marketing agents with five dimensions:
1. Task Completion - Pass rate, steps, error recovery
2. Business Impact - Prediction accuracy, segmentation quality
3. Compliance - Brand guideline adherence
4. Adaptability - Response to anomalies
5. Efficiency - Token cost, API calls, latency
"""
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
import time
import logging
from pathlib import Path

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MABTask:
    """Definition of a MAB evaluation task"""
    id: str
    name: str
    category: str  # customer_analytics, churn_prevention, campaign_design, budget_optimization
    difficulty: str  # easy, medium, hard
    objective: str  # The task objective to give to the agent
    success_criteria: List[str]  # List of criteria for success evaluation
    expected_tools: List[str]  # Tools expected to be used
    max_steps: int = 10
    timeout_seconds: int = 120

    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'name': self.name,
            'category': self.category,
            'difficulty': self.difficulty,
            'objective': self.objective,
            'success_criteria': self.success_criteria,
            'expected_tools': self.expected_tools,
            'max_steps': self.max_steps,
            'timeout_seconds': self.timeout_seconds
        }


@dataclass
class MABResult:
    """Result of a MAB task evaluation"""
    task_id: str
    success: bool
    steps: int
    latency_seconds: float
    tools_used: List[str]
    answer: str
    trace: List[Dict]
    error: Optional[str] = None
    criteria_met: Dict[str, bool] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'task_id': self.task_id,
            'success': self.success,
            'steps': self.steps,
            'latency_seconds': self.latency_seconds,
            'tools_used': self.tools_used,
            'answer': self.answer,
            'trace': self.trace,
            'error': self.error,
            'criteria_met': self.criteria_met,
            'metrics': self.metrics,
            'timestamp': self.timestamp.isoformat()
        }


class MABBenchmark:
    """
    Marketing Agent Benchmark Framework

    Evaluates marketing agents across 5 dimensions:
    - Task Completion
    - Business Impact
    - Compliance
    - Adaptability
    - Efficiency
    """

    # Standard MAB task definitions
    STANDARD_TASKS = [
        # Customer Analytics (5 tasks)
        MABTask(
            id="CA-001",
            name="Basic Customer Segmentation",
            category="customer_analytics",
            difficulty="easy",
            objective="Segment customers based on their purchase behavior using RFM analysis. Identify the key customer segments and their characteristics.",
            success_criteria=[
                "Uses RFM segmentation tool",
                "Identifies at least 3 distinct segments",
                "Provides segment characteristics",
                "Includes actionable insights"
            ],
            expected_tools=["sql_query", "rfm_segment"]
        ),
        MABTask(
            id="CA-002",
            name="Top Customer Identification",
            category="customer_analytics",
            difficulty="easy",
            objective="Identify the top 10% of customers by revenue and analyze their common characteristics.",
            success_criteria=[
                "Correctly identifies top 10% by revenue",
                "Analyzes customer characteristics",
                "Provides profile summary"
            ],
            expected_tools=["sql_query", "rfm_segment"]
        ),
        MABTask(
            id="CA-003",
            name="Purchase Pattern Analysis",
            category="customer_analytics",
            difficulty="medium",
            objective="Analyze purchase patterns to identify seasonal trends and recommend optimal campaign timing.",
            success_criteria=[
                "Queries transaction data",
                "Identifies temporal patterns",
                "Provides timing recommendations"
            ],
            expected_tools=["sql_query"]
        ),
        MABTask(
            id="CA-004",
            name="Customer Lifetime Value Estimation",
            category="customer_analytics",
            difficulty="medium",
            objective="Estimate customer lifetime value for different segments and identify which segments to prioritize for retention efforts.",
            success_criteria=[
                "Calculates CLV proxy metrics",
                "Segments by value",
                "Prioritizes segments for retention"
            ],
            expected_tools=["sql_query", "rfm_segment"]
        ),
        MABTask(
            id="CA-005",
            name="Cross-Segment Migration Analysis",
            category="customer_analytics",
            difficulty="hard",
            objective="Analyze how customers migrate between RFM segments over time and identify factors that predict positive or negative migration.",
            success_criteria=[
                "Performs temporal RFM analysis",
                "Identifies migration patterns",
                "Provides predictive factors"
            ],
            expected_tools=["sql_query", "rfm_segment"]
        ),

        # Churn Prevention (4 tasks)
        MABTask(
            id="CP-001",
            name="Basic Churn Risk Identification",
            category="churn_prevention",
            difficulty="easy",
            objective="Identify customers at high risk of churning and provide a list of the top 50 highest-risk customers.",
            success_criteria=[
                "Uses churn prediction tool",
                "Returns ranked list",
                "Provides risk scores"
            ],
            expected_tools=["predict_churn"]
        ),
        MABTask(
            id="CP-002",
            name="High-Value Churn Prevention",
            category="churn_prevention",
            difficulty="medium",
            objective="Identify high-value customers who are at risk of churning and design a retention campaign specifically for them.",
            success_criteria=[
                "Combines churn prediction with value analysis",
                "Targets high-value at-risk segment",
                "Generates retention campaign"
            ],
            expected_tools=["predict_churn", "rfm_segment", "generate_campaign"]
        ),
        MABTask(
            id="CP-003",
            name="Churn Factor Analysis",
            category="churn_prevention",
            difficulty="medium",
            objective="Analyze the key factors contributing to customer churn and provide actionable recommendations to reduce churn rate.",
            success_criteria=[
                "Identifies churn factors",
                "Quantifies factor importance",
                "Provides specific recommendations"
            ],
            expected_tools=["predict_churn", "sql_query"]
        ),
        MABTask(
            id="CP-004",
            name="Personalized Retention Strategy",
            category="churn_prevention",
            difficulty="hard",
            objective="For customers at risk of churning, design personalized retention strategies based on their individual characteristics and history.",
            success_criteria=[
                "Segments at-risk customers",
                "Creates personalized strategies",
                "Includes specific offers/content"
            ],
            expected_tools=["predict_churn", "rfm_segment", "generate_campaign", "generate_email"]
        ),

        # Campaign Design (4 tasks)
        MABTask(
            id="CD-001",
            name="Re-engagement Campaign",
            category="campaign_design",
            difficulty="easy",
            objective="Design a re-engagement campaign targeting customers who haven't purchased in the last 90 days.",
            success_criteria=[
                "Identifies dormant customers",
                "Creates campaign strategy",
                "Includes specific messaging"
            ],
            expected_tools=["sql_query", "generate_campaign"]
        ),
        MABTask(
            id="CD-002",
            name="Loyalty Program Launch",
            category="campaign_design",
            difficulty="medium",
            objective="Design a loyalty program launch campaign targeting your best customers (Champions segment) with exclusive benefits.",
            success_criteria=[
                "Identifies Champion segment",
                "Creates comprehensive campaign",
                "Includes loyalty benefits",
                "Provides email content"
            ],
            expected_tools=["rfm_segment", "generate_campaign", "generate_email"]
        ),
        MABTask(
            id="CD-003",
            name="Win-back Campaign",
            category="campaign_design",
            difficulty="medium",
            objective="Create a win-back campaign for customers who have churned, with personalized offers based on their previous purchase history.",
            success_criteria=[
                "Identifies churned customers",
                "Analyzes previous behavior",
                "Creates personalized win-back offers"
            ],
            expected_tools=["sql_query", "generate_campaign", "generate_email"]
        ),
        MABTask(
            id="CD-004",
            name="Multi-Segment Campaign Suite",
            category="campaign_design",
            difficulty="hard",
            objective="Design a complete campaign suite with different strategies for each major customer segment: Champions, At-Risk, and Hibernating customers.",
            success_criteria=[
                "Segments customers into three groups",
                "Creates distinct campaigns for each",
                "Provides coordinated strategy"
            ],
            expected_tools=["rfm_segment", "generate_campaign", "generate_email"]
        ),

        # Budget Optimization (2 tasks)
        MABTask(
            id="BO-001",
            name="Basic Budget Allocation",
            category="budget_optimization",
            difficulty="medium",
            objective="Allocate a $10,000 marketing budget across customer segments to maximize expected return.",
            success_criteria=[
                "Analyzes segment potential",
                "Provides specific allocations",
                "Explains rationale"
            ],
            expected_tools=["rfm_segment", "allocate_budget"]
        ),
        MABTask(
            id="BO-002",
            name="Constrained Budget Optimization",
            category="budget_optimization",
            difficulty="hard",
            objective="Allocate a $50,000 marketing budget with constraints: minimum $5,000 per segment, maximum 30% to any single segment, and prioritize retention over acquisition.",
            success_criteria=[
                "Respects all constraints",
                "Prioritizes retention",
                "Provides allocation with justification"
            ],
            expected_tools=["rfm_segment", "predict_churn", "allocate_budget"]
        )
    ]

    def __init__(
        self,
        agent,
        output_dir: Path = None,
        verbose: bool = True
    ):
        """
        Initialize the MAB benchmark.

        Args:
            agent: The marketing agent to evaluate
            output_dir: Directory to save results
            verbose: Whether to print progress
        """
        self.agent = agent
        self.output_dir = output_dir or Path("evaluation_results")
        self.output_dir.mkdir(exist_ok=True)
        self.verbose = verbose
        self.results: List[MABResult] = []

    def run_task(
        self,
        task: MABTask,
        context: Dict[str, Any] = None
    ) -> MABResult:
        """
        Run a single MAB task.

        Args:
            task: The task to run
            context: Optional context data

        Returns:
            MABResult with evaluation metrics
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Running: {task.name} ({task.id})")
            print(f"Category: {task.category} | Difficulty: {task.difficulty}")
            print(f"{'='*60}")

        start_time = time.time()

        try:
            # Run the agent
            result = self.agent.run(
                objective=task.objective,
                context=context
            )

            latency = time.time() - start_time

            # Extract tools used from trace
            tools_used = []
            for step in result.get('trace', []):
                if step.get('action'):
                    tools_used.append(step['action'])

            # Evaluate success criteria (basic evaluation)
            criteria_met = self._evaluate_criteria(
                task, result, tools_used
            )

            mab_result = MABResult(
                task_id=task.id,
                success=result.get('success', False) and all(criteria_met.values()),
                steps=result.get('steps', 0),
                latency_seconds=latency,
                tools_used=tools_used,
                answer=result.get('answer', ''),
                trace=result.get('trace', []),
                criteria_met=criteria_met
            )

        except Exception as e:
            latency = time.time() - start_time
            mab_result = MABResult(
                task_id=task.id,
                success=False,
                steps=0,
                latency_seconds=latency,
                tools_used=[],
                answer="",
                trace=[],
                error=str(e)
            )

        self.results.append(mab_result)

        if self.verbose:
            status = "PASS" if mab_result.success else "FAIL"
            print(f"\nResult: {status}")
            print(f"Steps: {mab_result.steps} | Latency: {mab_result.latency_seconds:.2f}s")
            print(f"Tools used: {mab_result.tools_used}")

        return mab_result

    def _evaluate_criteria(
        self,
        task: MABTask,
        result: Dict,
        tools_used: List[str]
    ) -> Dict[str, bool]:
        """Evaluate success criteria for a task"""

        criteria_met = {}

        # Check if expected tools were used
        for tool in task.expected_tools:
            key = f"used_{tool}"
            criteria_met[key] = tool in tools_used

        # Check if task completed successfully
        criteria_met['task_completed'] = result.get('success', False)

        # Check if answer is non-empty
        criteria_met['has_answer'] = bool(result.get('answer', '').strip())

        # Check step count is reasonable
        criteria_met['reasonable_steps'] = result.get('steps', 0) <= task.max_steps

        return criteria_met

    def run_benchmark(
        self,
        tasks: List[MABTask] = None,
        categories: List[str] = None,
        context: Dict[str, Any] = None,
        n_runs: int = 1
    ) -> Dict[str, Any]:
        """
        Run the full MAB benchmark.

        Args:
            tasks: List of tasks to run (default: STANDARD_TASKS)
            categories: Filter by category
            context: Context data for agent
            n_runs: Number of runs per task (for stability)

        Returns:
            Dictionary with benchmark results and metrics
        """
        tasks = tasks or self.STANDARD_TASKS

        # Filter by category if specified
        if categories:
            tasks = [t for t in tasks if t.category in categories]

        print(f"\n{'#'*60}")
        print("MARKETING AGENT BENCHMARK (MAB)")
        print(f"{'#'*60}")
        print(f"Tasks: {len(tasks)} | Runs per task: {n_runs}")
        print(f"Categories: {set(t.category for t in tasks)}")

        all_results = []
        for run in range(n_runs):
            if n_runs > 1:
                print(f"\n--- Run {run + 1}/{n_runs} ---")

            for task in tasks:
                result = self.run_task(task, context)
                all_results.append(result)

        # Calculate aggregate metrics
        metrics = self._calculate_aggregate_metrics(all_results, tasks)

        # Save results
        self._save_results(all_results, metrics)

        return metrics

    def _calculate_aggregate_metrics(
        self,
        results: List[MABResult],
        tasks: List[MABTask]
    ) -> Dict[str, Any]:
        """Calculate aggregate benchmark metrics"""

        # Task completion metrics
        total_tasks = len(results)
        successful = sum(1 for r in results if r.success)
        completion_rate = successful / total_tasks if total_tasks > 0 else 0

        # By category
        category_metrics = {}
        for category in set(t.category for t in tasks):
            cat_results = [r for r in results if any(
                t.id == r.task_id and t.category == category for t in tasks
            )]
            cat_success = sum(1 for r in cat_results if r.success)
            category_metrics[category] = {
                'total': len(cat_results),
                'success': cat_success,
                'rate': cat_success / len(cat_results) if cat_results else 0
            }

        # Efficiency metrics
        latencies = [r.latency_seconds for r in results if r.success]
        steps = [r.steps for r in results if r.success]

        metrics = {
            'task_completion': {
                'total_tasks': total_tasks,
                'successful': successful,
                'completion_rate': completion_rate,
                'by_category': category_metrics
            },
            'efficiency': {
                'avg_latency_seconds': np.mean(latencies) if latencies else 0,
                'avg_steps': np.mean(steps) if steps else 0,
                'median_steps': np.median(steps) if steps else 0
            },
            'tool_usage': self._analyze_tool_usage(results),
            'timestamp': datetime.now().isoformat()
        }

        return metrics

    def _analyze_tool_usage(self, results: List[MABResult]) -> Dict[str, Any]:
        """Analyze tool usage patterns"""

        all_tools = []
        for r in results:
            all_tools.extend(r.tools_used)

        from collections import Counter
        tool_counts = Counter(all_tools)

        return {
            'total_tool_calls': len(all_tools),
            'unique_tools': len(tool_counts),
            'tool_frequency': dict(tool_counts)
        }

    def _save_results(
        self,
        results: List[MABResult],
        metrics: Dict[str, Any]
    ):
        """Save benchmark results to files"""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save detailed results
        results_path = self.output_dir / f"mab_results_{timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump([r.to_dict() for r in results], f, indent=2)

        # Save metrics summary
        metrics_path = self.output_dir / f"mab_metrics_{timestamp}.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"\nResults saved to: {self.output_dir}")

    def print_summary(self):
        """Print a summary of benchmark results"""

        if not self.results:
            print("No results to summarize")
            return

        print(f"\n{'='*60}")
        print("MAB BENCHMARK SUMMARY")
        print(f"{'='*60}")

        # Overall metrics
        total = len(self.results)
        passed = sum(1 for r in self.results if r.success)
        print(f"\nTask Completion: {passed}/{total} ({passed/total*100:.1f}%)")

        # By category
        from collections import defaultdict
        by_category = defaultdict(list)
        for r in self.results:
            for task in self.STANDARD_TASKS:
                if task.id == r.task_id:
                    by_category[task.category].append(r)
                    break

        print("\nBy Category:")
        for cat, cat_results in sorted(by_category.items()):
            cat_passed = sum(1 for r in cat_results if r.success)
            print(f"  {cat}: {cat_passed}/{len(cat_results)}")

        # Efficiency
        successful_results = [r for r in self.results if r.success]
        if successful_results:
            avg_steps = np.mean([r.steps for r in successful_results])
            avg_latency = np.mean([r.latency_seconds for r in successful_results])
            print(f"\nAverage Steps: {avg_steps:.1f}")
            print(f"Average Latency: {avg_latency:.2f}s")
