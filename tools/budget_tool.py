"""
Budget Optimization Tool - Optimize marketing budget allocation across segments
"""
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from scipy.optimize import minimize, LinearConstraint

from .base_tool import BaseTool, ToolResult
import config


class BudgetOptimizationTool(BaseTool):
    """Tool for optimizing marketing budget allocation across customer segments"""

    def __init__(self):
        super().__init__(
            name="allocate_budget",
            description="Optimize marketing budget allocation across customer segments"
        )

    def _calculate_expected_value(
        self,
        segment_data: pd.DataFrame,
        budget_allocation: np.ndarray,
        response_rate_col: str = 'expected_response_rate',
        value_col: str = 'avg_value',
        cost_per_contact: float = 1.0
    ) -> float:
        """Calculate expected value for a given budget allocation"""

        total_value = 0
        for i, (_, segment) in enumerate(segment_data.iterrows()):
            # Contacts possible with this budget
            contacts = budget_allocation[i] / cost_per_contact

            # Cap at segment size
            contacts = min(contacts, segment.get('size', float('inf')))

            # Expected conversions
            response_rate = segment.get(response_rate_col, 0.1)
            conversions = contacts * response_rate

            # Expected value
            avg_value = segment.get(value_col, 100)
            segment_value = conversions * avg_value

            total_value += segment_value

        return total_value

    def _optimize_budget(
        self,
        segment_data: pd.DataFrame,
        total_budget: float,
        min_per_segment: float = None,
        max_per_segment: float = None,
        cost_per_contact: float = 1.0
    ) -> Dict[str, Any]:
        """Optimize budget allocation using expected value maximization"""

        n_segments = len(segment_data)
        min_budget = min_per_segment or config.MIN_BUDGET_PER_SEGMENT
        max_budget = max_per_segment or min(
            config.MAX_BUDGET_PER_SEGMENT,
            total_budget * 0.5  # No single segment gets more than 50%
        )

        # Initial allocation: equal distribution
        x0 = np.full(n_segments, total_budget / n_segments)

        # Objective: negative expected value (minimize negative = maximize)
        def objective(x):
            return -self._calculate_expected_value(
                segment_data, x, cost_per_contact=cost_per_contact
            )

        # Constraint: sum of allocations equals total budget
        constraints = [
            {'type': 'eq', 'fun': lambda x: np.sum(x) - total_budget}
        ]

        # Bounds: min and max per segment
        bounds = [(min_budget, max_budget) for _ in range(n_segments)]

        # Optimize
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )

        optimal_allocation = result.x
        expected_value = -result.fun

        return {
            'allocation': optimal_allocation,
            'expected_value': expected_value,
            'success': result.success,
            'message': result.message
        }

    def _calculate_roi_priority(
        self,
        segment_data: pd.DataFrame
    ) -> pd.DataFrame:
        """Calculate ROI priority score for each segment"""

        df = segment_data.copy()

        # Calculate priority score based on:
        # - Expected response rate (higher is better)
        # - Average value (higher is better)
        # - Size (larger segments have more potential)

        if 'expected_response_rate' in df.columns:
            df['response_score'] = df['expected_response_rate'] / df['expected_response_rate'].max()
        else:
            df['response_score'] = 0.5

        if 'avg_value' in df.columns:
            df['value_score'] = df['avg_value'] / df['avg_value'].max()
        else:
            df['value_score'] = 0.5

        if 'size' in df.columns:
            df['size_score'] = np.log1p(df['size']) / np.log1p(df['size'].max())
        else:
            df['size_score'] = 0.5

        # Combined priority score (weighted)
        df['priority_score'] = (
            0.4 * df['response_score'] +
            0.4 * df['value_score'] +
            0.2 * df['size_score']
        )

        return df

    def execute(
        self,
        segment_data,
        total_budget: float,
        min_per_segment: Optional[float] = None,
        max_per_segment: Optional[float] = None,
        cost_per_contact: float = 1.0,
        optimization_method: str = "expected_value"
    ) -> ToolResult:
        """
        Optimize budget allocation across customer segments

        Args:
            segment_data: DataFrame or dict with segment info (name, size, avg_value, expected_response_rate)
            total_budget: Total marketing budget to allocate
            min_per_segment: Minimum budget per segment
            max_per_segment: Maximum budget per segment
            cost_per_contact: Cost to contact one customer
            optimization_method: "expected_value" or "roi_priority"

        Returns:
            ToolResult with budget allocation
        """
        try:
            if total_budget <= 0:
                return ToolResult(
                    success=False,
                    data=None,
                    message="Total budget must be positive"
                )

            # Convert dict to DataFrame if necessary
            if isinstance(segment_data, dict):
                # Handle various dict formats
                if 'columns' in segment_data and 'data' in segment_data:
                    # Format: {"columns": [...], "data": [[...], ...]}
                    segment_data = pd.DataFrame(segment_data['data'], columns=segment_data['columns'])
                elif 'customers' in segment_data:
                    # Format: {"customers": [{...}, {...}, ...]}
                    segment_data = pd.DataFrame(segment_data['customers'])
                else:
                    # Try direct conversion
                    segment_data = pd.DataFrame(segment_data)

            if len(segment_data) == 0:
                return ToolResult(
                    success=False,
                    data=None,
                    message="No segment data provided"
                )

            # Ensure required columns exist with defaults
            if 'segment' not in segment_data.columns and 'name' not in segment_data.columns:
                segment_data['segment'] = [f"Segment_{i}" for i in range(len(segment_data))]

            segment_col = 'segment' if 'segment' in segment_data.columns else 'name'

            if 'expected_response_rate' not in segment_data.columns:
                # Default response rates based on segment type
                segment_data['expected_response_rate'] = 0.1

            if 'avg_value' not in segment_data.columns:
                segment_data['avg_value'] = 100

            if 'size' not in segment_data.columns:
                segment_data['size'] = 1000

            # Calculate priority scores
            segment_data = self._calculate_roi_priority(segment_data)

            if optimization_method == "expected_value":
                # Optimization-based allocation
                opt_result = self._optimize_budget(
                    segment_data,
                    total_budget,
                    min_per_segment,
                    max_per_segment,
                    cost_per_contact
                )
                allocation = opt_result['allocation']
                expected_value = opt_result['expected_value']

            else:  # roi_priority
                # Priority-based allocation
                total_priority = segment_data['priority_score'].sum()
                allocation = (
                    segment_data['priority_score'] / total_priority * total_budget
                ).values

                # Apply min/max constraints
                min_b = min_per_segment or config.MIN_BUDGET_PER_SEGMENT
                max_b = max_per_segment or total_budget * 0.5
                allocation = np.clip(allocation, min_b, max_b)

                # Re-normalize to total budget
                allocation = allocation * (total_budget / allocation.sum())

                expected_value = self._calculate_expected_value(
                    segment_data, allocation, cost_per_contact=cost_per_contact
                )

            # Create allocation DataFrame
            allocation_df = pd.DataFrame({
                'segment': segment_data[segment_col].values,
                'budget': allocation,
                'budget_pct': allocation / total_budget * 100,
                'size': segment_data['size'].values,
                'expected_response_rate': segment_data['expected_response_rate'].values,
                'avg_value': segment_data['avg_value'].values,
                'priority_score': segment_data['priority_score'].values,
                'expected_contacts': allocation / cost_per_contact,
                'expected_conversions': (allocation / cost_per_contact) * segment_data['expected_response_rate'].values,
                'expected_revenue': (allocation / cost_per_contact) * segment_data['expected_response_rate'].values * segment_data['avg_value'].values
            })

            # Calculate ROI
            allocation_df['expected_roi'] = (
                (allocation_df['expected_revenue'] - allocation_df['budget']) /
                allocation_df['budget'] * 100
            )

            # Sort by budget allocation
            allocation_df = allocation_df.sort_values('budget', ascending=False)

            # Summary metrics
            total_expected_revenue = allocation_df['expected_revenue'].sum()
            total_expected_roi = (total_expected_revenue - total_budget) / total_budget * 100
            total_expected_conversions = allocation_df['expected_conversions'].sum()

            message = (
                f"Budget allocation optimized using {optimization_method}. "
                f"Total budget: ${total_budget:,.2f}. "
                f"Expected revenue: ${total_expected_revenue:,.2f}. "
                f"Expected ROI: {total_expected_roi:.1f}%."
            )

            return ToolResult(
                success=True,
                data=allocation_df,
                message=message,
                metadata={
                    'total_budget': total_budget,
                    'expected_value': expected_value,
                    'expected_revenue': total_expected_revenue,
                    'expected_roi': total_expected_roi,
                    'expected_conversions': total_expected_conversions,
                    'optimization_method': optimization_method,
                    'n_segments': len(allocation_df)
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message=f"Budget optimization failed: {str(e)}"
            )

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "segment_data": {
                    "type": "object",
                    "description": "DataFrame with segment info (name/segment, size, avg_value, expected_response_rate)"
                },
                "total_budget": {
                    "type": "number",
                    "description": "Total marketing budget to allocate"
                },
                "min_per_segment": {
                    "type": "number",
                    "description": "Minimum budget per segment"
                },
                "max_per_segment": {
                    "type": "number",
                    "description": "Maximum budget per segment"
                },
                "cost_per_contact": {
                    "type": "number",
                    "description": "Cost to contact one customer",
                    "default": 1.0
                },
                "optimization_method": {
                    "type": "string",
                    "description": "Optimization method to use",
                    "enum": ["expected_value", "roi_priority"],
                    "default": "expected_value"
                }
            },
            "required": ["segment_data", "total_budget"]
        }
