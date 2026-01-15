"""
RFM Segmentation Tool - Customer segmentation using Recency, Frequency, Monetary analysis
"""
from typing import Any, Dict, List, Optional
from datetime import datetime
import pandas as pd
import numpy as np

from .base_tool import BaseTool, ToolResult
import config


class RFMSegmentationTool(BaseTool):
    """Tool for computing RFM scores and customer segments"""

    # RFM Segment definitions based on scores
    SEGMENT_DEFINITIONS = {
        'Champions': {'R': [4, 5], 'F': [4, 5], 'M': [4, 5]},
        'Loyal Customers': {'R': [3, 4, 5], 'F': [3, 4, 5], 'M': [3, 4, 5]},
        'Potential Loyalists': {'R': [4, 5], 'F': [2, 3], 'M': [2, 3, 4]},
        'Recent Customers': {'R': [4, 5], 'F': [1], 'M': [1, 2, 3]},
        'Promising': {'R': [3, 4], 'F': [1, 2], 'M': [1, 2]},
        'Needs Attention': {'R': [2, 3], 'F': [2, 3], 'M': [2, 3]},
        'About to Sleep': {'R': [2, 3], 'F': [1, 2], 'M': [1, 2]},
        'At Risk': {'R': [1, 2], 'F': [3, 4, 5], 'M': [3, 4, 5]},
        'Cant Lose Them': {'R': [1], 'F': [4, 5], 'M': [4, 5]},
        'Hibernating': {'R': [1, 2], 'F': [1, 2], 'M': [1, 2]},
        'Lost': {'R': [1], 'F': [1], 'M': [1, 2]}
    }

    def __init__(self):
        super().__init__(
            name="rfm_segment",
            description="Compute RFM (Recency, Frequency, Monetary) scores and segment customers"
        )

    def _calculate_rfm(
        self,
        df: pd.DataFrame,
        customer_id_col: str,
        date_col: str,
        amount_col: str,
        reference_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Calculate RFM values for each customer"""

        # Convert date column
        df[date_col] = pd.to_datetime(df[date_col])

        # Reference date for recency calculation
        if reference_date is None:
            reference_date = df[date_col].max() + pd.Timedelta(days=1)

        # Aggregate by customer
        rfm = df.groupby(customer_id_col).agg({
            date_col: lambda x: (reference_date - x.max()).days,  # Recency
            customer_id_col: 'count',  # Frequency (use customer_id for count)
            amount_col: 'sum'  # Monetary
        }).rename(columns={
            date_col: 'Recency',
            customer_id_col: 'Frequency',
            amount_col: 'Monetary'
        })

        # Reset index to make customer_id a column
        rfm = rfm.reset_index()

        return rfm

    def _assign_rfm_scores(
        self,
        rfm: pd.DataFrame,
        r_quantiles: int = 5,
        f_quantiles: int = 5,
        m_quantiles: int = 5
    ) -> pd.DataFrame:
        """Assign RFM scores (1-5) based on quintiles"""

        # Recency: lower is better, so reverse the labels
        rfm['R_Score'] = pd.qcut(
            rfm['Recency'].rank(method='first'),
            q=r_quantiles,
            labels=range(r_quantiles, 0, -1)
        ).astype(int)

        # Frequency: higher is better
        rfm['F_Score'] = pd.qcut(
            rfm['Frequency'].rank(method='first'),
            q=f_quantiles,
            labels=range(1, f_quantiles + 1)
        ).astype(int)

        # Monetary: higher is better
        rfm['M_Score'] = pd.qcut(
            rfm['Monetary'].rank(method='first'),
            q=m_quantiles,
            labels=range(1, m_quantiles + 1)
        ).astype(int)

        # Combined RFM Score
        rfm['RFM_Score'] = (
            rfm['R_Score'].astype(str) +
            rfm['F_Score'].astype(str) +
            rfm['M_Score'].astype(str)
        )

        # Average RFM Score for simple ranking
        rfm['RFM_Avg'] = (rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']) / 3

        return rfm

    def _assign_segments(self, rfm: pd.DataFrame) -> pd.DataFrame:
        """Assign customer segments based on RFM scores"""

        def get_segment(row):
            r, f, m = row['R_Score'], row['F_Score'], row['M_Score']

            for segment, criteria in self.SEGMENT_DEFINITIONS.items():
                if (r in criteria['R'] and
                    f in criteria['F'] and
                    m in criteria['M']):
                    return segment

            # Default segment based on average score
            avg = (r + f + m) / 3
            if avg >= 4:
                return 'Loyal Customers'
            elif avg >= 3:
                return 'Needs Attention'
            else:
                return 'Hibernating'

        rfm['Segment'] = rfm.apply(get_segment, axis=1)
        return rfm

    def execute(
        self,
        data: Optional[pd.DataFrame] = None,
        customer_ids: Optional[List] = None,
        customer_id_col: str = 'CustomerID',
        date_col: str = 'InvoiceDate',
        amount_col: str = 'TotalAmount',
        reference_date: Optional[str] = None
    ) -> ToolResult:
        """
        Compute RFM segmentation for customers

        Args:
            data: Transaction DataFrame (if not provided, will query database)
            customer_ids: Optional list of specific customer IDs to analyze
            customer_id_col: Column name for customer ID
            date_col: Column name for transaction date
            amount_col: Column name for transaction amount
            reference_date: Reference date for recency calculation (ISO format)

        Returns:
            ToolResult with RFM analysis results
        """
        try:
            if data is None:
                return ToolResult(
                    success=False,
                    data=None,
                    message="Transaction data must be provided"
                )

            # Filter by customer IDs if provided
            if customer_ids:
                data = data[data[customer_id_col].isin(customer_ids)]

            if len(data) == 0:
                return ToolResult(
                    success=False,
                    data=None,
                    message="No data found for specified customers"
                )

            # Parse reference date
            ref_date = None
            if reference_date:
                ref_date = pd.to_datetime(reference_date)

            # Calculate RFM
            rfm = self._calculate_rfm(
                data, customer_id_col, date_col, amount_col, ref_date
            )

            # Assign scores
            rfm = self._assign_rfm_scores(rfm)

            # Assign segments
            rfm = self._assign_segments(rfm)

            # Calculate segment summary
            segment_summary = rfm.groupby('Segment').agg({
                customer_id_col: 'count',
                'Monetary': ['sum', 'mean'],
                'Frequency': 'mean',
                'Recency': 'mean'
            }).round(2)

            segment_summary.columns = [
                'Customer_Count', 'Total_Revenue', 'Avg_Revenue',
                'Avg_Frequency', 'Avg_Recency_Days'
            ]
            segment_summary = segment_summary.sort_values(
                'Total_Revenue', ascending=False
            ).reset_index()

            message = (
                f"RFM segmentation complete. "
                f"Analyzed {len(rfm)} customers into {rfm['Segment'].nunique()} segments."
            )

            return ToolResult(
                success=True,
                data={
                    'rfm_detail': rfm,
                    'segment_summary': segment_summary
                },
                message=message,
                metadata={
                    'total_customers': len(rfm),
                    'segments': rfm['Segment'].value_counts().to_dict()
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message=f"RFM segmentation failed: {str(e)}"
            )

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "data": {
                    "type": "object",
                    "description": "Transaction DataFrame"
                },
                "customer_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of customer IDs to analyze"
                },
                "customer_id_col": {
                    "type": "string",
                    "description": "Column name for customer ID",
                    "default": "CustomerID"
                },
                "date_col": {
                    "type": "string",
                    "description": "Column name for transaction date",
                    "default": "InvoiceDate"
                },
                "amount_col": {
                    "type": "string",
                    "description": "Column name for transaction amount",
                    "default": "TotalAmount"
                },
                "reference_date": {
                    "type": "string",
                    "description": "Reference date for recency (ISO format)"
                }
            },
            "required": []
        }
