"""
Evaluation Metrics for MarketingAgent

Provides metrics calculation for the MAB framework dimensions.
"""
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix
)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate classification metrics for churn prediction evaluation.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (for AUC)

    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }

    if y_proba is not None:
        try:
            metrics['auc'] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics['auc'] = 0.0

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)

    return metrics


def calculate_rfm_agreement(
    rfm_auto: pd.DataFrame,
    rfm_manual: pd.DataFrame,
    segment_col: str = 'Segment',
    customer_col: str = 'CustomerID'
) -> Dict[str, float]:
    """
    Calculate agreement between automated and manual RFM segmentation.

    Args:
        rfm_auto: Automated RFM segmentation results
        rfm_manual: Manual/baseline RFM segmentation
        segment_col: Column name for segment
        customer_col: Column name for customer ID

    Returns:
        Dictionary with agreement metrics
    """
    # Merge on customer ID
    merged = rfm_auto.merge(
        rfm_manual,
        on=customer_col,
        suffixes=('_auto', '_manual')
    )

    if len(merged) == 0:
        return {'agreement': 0.0, 'matched_customers': 0}

    # Calculate exact segment agreement
    exact_match = (
        merged[f'{segment_col}_auto'] == merged[f'{segment_col}_manual']
    ).mean()

    return {
        'agreement': exact_match,
        'matched_customers': len(merged),
        'total_auto': len(rfm_auto),
        'total_manual': len(rfm_manual)
    }


def calculate_campaign_quality(
    campaign: Dict[str, Any],
    brand_guidelines: Optional[Dict[str, Any]] = None
) -> Dict[str, float]:
    """
    Evaluate campaign quality metrics.

    Args:
        campaign: Generated campaign dictionary
        brand_guidelines: Optional brand compliance guidelines

    Returns:
        Dictionary with quality metrics
    """
    metrics = {
        'has_strategy': 0.0,
        'has_key_messages': 0.0,
        'has_offer': 0.0,
        'has_metrics': 0.0,
        'has_timeline': 0.0,
        'completeness_score': 0.0
    }

    # Check for required sections
    sections = campaign.get('sections', campaign)

    if sections.get('strategy'):
        metrics['has_strategy'] = 1.0
    if sections.get('key_messages'):
        metrics['has_key_messages'] = 1.0
    if sections.get('offer'):
        metrics['has_offer'] = 1.0
    if sections.get('metrics'):
        metrics['has_metrics'] = 1.0
    if sections.get('timeline'):
        metrics['has_timeline'] = 1.0

    # Calculate completeness score
    metrics['completeness_score'] = np.mean([
        metrics['has_strategy'],
        metrics['has_key_messages'],
        metrics['has_offer'],
        metrics['has_metrics'],
        metrics['has_timeline']
    ])

    # Brand compliance (if guidelines provided)
    if brand_guidelines:
        metrics['brand_compliance'] = _check_brand_compliance(
            campaign, brand_guidelines
        )

    return metrics


def _check_brand_compliance(
    campaign: Dict[str, Any],
    guidelines: Dict[str, Any]
) -> float:
    """Check campaign compliance with brand guidelines"""

    violations = 0
    checks = 0

    # Check for forbidden words
    forbidden_words = guidelines.get('forbidden_words', [])
    campaign_text = str(campaign).lower()

    for word in forbidden_words:
        checks += 1
        if word.lower() in campaign_text:
            violations += 1

    # Check for required elements
    required_elements = guidelines.get('required_elements', [])
    for element in required_elements:
        checks += 1
        if element.lower() not in campaign_text:
            violations += 1

    if checks == 0:
        return 1.0

    return 1.0 - (violations / checks)


def calculate_budget_allocation_quality(
    allocation: pd.DataFrame,
    total_budget: float,
    constraints: Optional[Dict[str, Any]] = None
) -> Dict[str, float]:
    """
    Evaluate budget allocation quality.

    Args:
        allocation: Budget allocation DataFrame
        total_budget: Total budget that should be allocated
        constraints: Optional constraints (min/max per segment, etc.)

    Returns:
        Dictionary with allocation quality metrics
    """
    metrics = {}

    # Check budget utilization
    allocated = allocation['budget'].sum()
    metrics['utilization'] = allocated / total_budget if total_budget > 0 else 0

    # Check allocation variance (even distribution would be 1/n for each)
    n_segments = len(allocation)
    if n_segments > 0:
        expected_even = total_budget / n_segments
        variance = np.var(allocation['budget'])
        max_variance = (total_budget - expected_even) ** 2
        metrics['distribution_score'] = 1 - (variance / max_variance) if max_variance > 0 else 1

    # Check constraints if provided
    if constraints:
        constraint_violations = 0
        constraint_checks = 0

        if 'min_per_segment' in constraints:
            min_budget = constraints['min_per_segment']
            constraint_checks += 1
            if allocation['budget'].min() < min_budget:
                constraint_violations += 1

        if 'max_per_segment' in constraints:
            max_budget = constraints['max_per_segment']
            constraint_checks += 1
            if allocation['budget'].max() > max_budget:
                constraint_violations += 1

        if 'max_percentage' in constraints:
            max_pct = constraints['max_percentage']
            constraint_checks += 1
            if (allocation['budget'] / total_budget).max() > max_pct:
                constraint_violations += 1

        metrics['constraint_compliance'] = (
            1 - (constraint_violations / constraint_checks)
            if constraint_checks > 0 else 1.0
        )

    # Expected ROI (if available)
    if 'expected_roi' in allocation.columns:
        metrics['avg_expected_roi'] = allocation['expected_roi'].mean()

    return metrics


def calculate_efficiency_metrics(
    traces: List[List[Dict]],
    latencies: List[float],
    token_counts: Optional[List[int]] = None
) -> Dict[str, float]:
    """
    Calculate efficiency metrics for agent execution.

    Args:
        traces: List of reasoning traces
        latencies: List of execution latencies
        token_counts: Optional list of token counts

    Returns:
        Dictionary with efficiency metrics
    """
    metrics = {}

    # Latency metrics
    if latencies:
        metrics['avg_latency'] = np.mean(latencies)
        metrics['median_latency'] = np.median(latencies)
        metrics['max_latency'] = np.max(latencies)
        metrics['min_latency'] = np.min(latencies)

    # Step count metrics
    step_counts = [len(trace) for trace in traces]
    if step_counts:
        metrics['avg_steps'] = np.mean(step_counts)
        metrics['median_steps'] = np.median(step_counts)
        metrics['max_steps'] = np.max(step_counts)

    # Token metrics (if available)
    if token_counts:
        metrics['avg_tokens'] = np.mean(token_counts)
        metrics['total_tokens'] = np.sum(token_counts)

    return metrics


def generate_evaluation_report(
    results: List[Dict],
    metrics: Dict[str, Any]
) -> str:
    """
    Generate a formatted evaluation report.

    Args:
        results: List of task results
        metrics: Aggregate metrics

    Returns:
        Formatted report string
    """
    report = []
    report.append("=" * 60)
    report.append("MARKETING AGENT BENCHMARK EVALUATION REPORT")
    report.append("=" * 60)

    # Task Completion
    tc = metrics.get('task_completion', {})
    report.append("\n## Task Completion")
    report.append(f"Total Tasks: {tc.get('total_tasks', 0)}")
    report.append(f"Successful: {tc.get('successful', 0)}")
    report.append(f"Completion Rate: {tc.get('completion_rate', 0):.1%}")

    if 'by_category' in tc:
        report.append("\nBy Category:")
        for cat, cat_metrics in tc['by_category'].items():
            rate = cat_metrics.get('rate', 0)
            report.append(f"  - {cat}: {rate:.1%}")

    # Efficiency
    eff = metrics.get('efficiency', {})
    report.append("\n## Efficiency")
    report.append(f"Average Latency: {eff.get('avg_latency_seconds', 0):.2f}s")
    report.append(f"Average Steps: {eff.get('avg_steps', 0):.1f}")

    # Tool Usage
    tools = metrics.get('tool_usage', {})
    report.append("\n## Tool Usage")
    report.append(f"Total Tool Calls: {tools.get('total_tool_calls', 0)}")
    if 'tool_frequency' in tools:
        report.append("Tool Frequency:")
        for tool, count in sorted(
            tools['tool_frequency'].items(),
            key=lambda x: -x[1]
        ):
            report.append(f"  - {tool}: {count}")

    report.append("\n" + "=" * 60)

    return "\n".join(report)
