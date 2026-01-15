"""
Evaluation module for MarketingAgent

Implements the Marketing Agent Benchmark (MAB) framework.
"""
from .mab_benchmark import MABBenchmark, MABTask, MABResult
from .metrics import calculate_metrics

__all__ = ["MABBenchmark", "MABTask", "MABResult", "calculate_metrics"]
