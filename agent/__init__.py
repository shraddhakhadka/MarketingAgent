"""
MarketingAgent Core Module

This module provides the ReAct-based reasoning agent for autonomous marketing tasks.
"""

from .react_agent import MarketingAgent, AgentState, ReasoningStep

__all__ = [
    "MarketingAgent",
    "AgentState",
    "ReasoningStep",
]
