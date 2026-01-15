"""
MarketingAgent Tools Module

This module provides specialized tools for marketing tasks including:
- SQL querying (natural language to SQL)
- RFM segmentation
- Churn prediction
- Campaign generation
- Email content creation
- Budget optimization
"""

from .sql_tool import SQLQueryTool
from .rfm_tool import RFMSegmentationTool
from .churn_tool import ChurnPredictionTool
from .campaign_tool import CampaignGenerationTool
from .email_tool import EmailGenerationTool
from .budget_tool import BudgetOptimizationTool

__all__ = [
    "SQLQueryTool",
    "RFMSegmentationTool",
    "ChurnPredictionTool",
    "CampaignGenerationTool",
    "EmailGenerationTool",
    "BudgetOptimizationTool",
]
