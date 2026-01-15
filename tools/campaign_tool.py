"""
Campaign Generation Tool - Create marketing campaign strategies using LLM
"""
from typing import Any, Dict, List, Optional
from datetime import datetime
from openai import OpenAI

from .base_tool import BaseTool, ToolResult
import config


class CampaignGenerationTool(BaseTool):
    """Tool for generating marketing campaign strategies"""

    CAMPAIGN_TEMPLATE = """
## Campaign: {campaign_name}

### Overview
- **Objective**: {objective}
- **Target Segment**: {segment}
- **Channel**: {channel}
- **Duration**: {duration}

### Strategy
{strategy}

### Key Messages
{key_messages}

### Offer/Incentive
{offer}

### Success Metrics
{metrics}

### Timeline
{timeline}

### Budget Allocation
{budget_breakdown}
"""

    def __init__(self):
        super().__init__(
            name="generate_campaign",
            description="Generate a marketing campaign strategy for a target segment"
        )
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

    def _generate_campaign_with_llm(
        self,
        segment: str,
        objective: str,
        channel: str,
        segment_data: Optional[Dict] = None,
        budget: Optional[float] = None,
        duration_days: int = 30,
        brand_guidelines: Optional[str] = None
    ) -> Dict[str, str]:
        """Generate campaign strategy using LLM"""

        segment_context = ""
        if segment_data:
            segment_context = f"""
Segment Profile:
- Size: {segment_data.get('size', 'N/A')} customers
- Average Value: ${segment_data.get('avg_value', 'N/A')}
- Average Recency: {segment_data.get('avg_recency', 'N/A')} days
- Churn Risk: {segment_data.get('churn_risk', 'N/A')}
"""

        budget_context = f"Budget: ${budget:,.2f}" if budget else "Budget: To be determined"

        brand_context = ""
        if brand_guidelines:
            brand_context = f"\nBrand Guidelines:\n{brand_guidelines}"

        prompt = f"""You are an expert marketing strategist. Create a detailed marketing campaign strategy.

Campaign Parameters:
- Target Segment: {segment}
- Objective: {objective}
- Primary Channel: {channel}
- Duration: {duration_days} days
- {budget_context}
{segment_context}
{brand_context}

Generate a comprehensive campaign with the following sections:

1. CAMPAIGN_NAME: A catchy, descriptive name for the campaign

2. STRATEGY: A 2-3 paragraph strategy explaining the approach, rationale, and how it addresses the objective for this segment

3. KEY_MESSAGES: 3-4 bullet points with the core messages to communicate

4. OFFER: Specific offer or incentive (discount percentage, free trial, exclusive access, etc.) that makes sense for this segment and objective

5. METRICS: 4-5 specific KPIs to track success with target values

6. TIMELINE: Week-by-week execution plan

7. BUDGET_BREAKDOWN: How to allocate the budget across activities (percentages)

Format your response as:
CAMPAIGN_NAME: [name]
STRATEGY: [strategy]
KEY_MESSAGES:
- [message 1]
- [message 2]
- [message 3]
OFFER: [offer details]
METRICS:
- [metric 1]: [target]
- [metric 2]: [target]
TIMELINE:
Week 1: [activities]
Week 2: [activities]
...
BUDGET_BREAKDOWN:
- [activity]: [percentage]%
"""

        response = self.client.responses.create(
            model=config.OPENAI_MODEL,
            input=prompt
        )

        content = response.output_text

        # Parse the response
        sections = {
            'campaign_name': '',
            'strategy': '',
            'key_messages': '',
            'offer': '',
            'metrics': '',
            'timeline': '',
            'budget_breakdown': ''
        }

        current_section = None
        current_content = []

        for line in content.split('\n'):
            line_upper = line.upper().strip()

            if line_upper.startswith('CAMPAIGN_NAME:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'campaign_name'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('STRATEGY:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'strategy'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('KEY_MESSAGES:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'key_messages'
                current_content = []
            elif line_upper.startswith('OFFER:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'offer'
                current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
            elif line_upper.startswith('METRICS:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'metrics'
                current_content = []
            elif line_upper.startswith('TIMELINE:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'timeline'
                current_content = []
            elif line_upper.startswith('BUDGET_BREAKDOWN:') or line_upper.startswith('BUDGET BREAKDOWN:'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'budget_breakdown'
                current_content = []
            elif current_section:
                current_content.append(line)

        # Don't forget the last section
        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()

        return sections

    def execute(
        self,
        segment: str,
        objective: str,
        channel: str = "email",
        segment_data: Optional[Dict] = None,
        budget: Optional[float] = None,
        duration_days: int = 30,
        brand_guidelines: Optional[str] = None
    ) -> ToolResult:
        """
        Generate a marketing campaign strategy

        Args:
            segment: Target customer segment name
            objective: Campaign objective (retention, acquisition, reactivation, etc.)
            channel: Primary marketing channel
            segment_data: Optional dict with segment profile data
            budget: Optional budget in dollars
            duration_days: Campaign duration in days
            brand_guidelines: Optional brand voice/style guidelines

        Returns:
            ToolResult with campaign strategy
        """
        try:
            # Validate inputs
            if objective.lower() not in config.CAMPAIGN_OBJECTIVES:
                self.logger.warning(
                    f"Objective '{objective}' not in standard list. Proceeding anyway."
                )

            if channel.lower() not in config.CAMPAIGN_CHANNELS:
                self.logger.warning(
                    f"Channel '{channel}' not in standard list. Proceeding anyway."
                )

            # Generate campaign
            sections = self._generate_campaign_with_llm(
                segment=segment,
                objective=objective,
                channel=channel,
                segment_data=segment_data,
                budget=budget,
                duration_days=duration_days,
                brand_guidelines=brand_guidelines
            )

            # Format campaign document
            campaign_doc = self.CAMPAIGN_TEMPLATE.format(
                campaign_name=sections['campaign_name'],
                objective=objective.title(),
                segment=segment,
                channel=channel.title(),
                duration=f"{duration_days} days",
                strategy=sections['strategy'],
                key_messages=sections['key_messages'],
                offer=sections['offer'],
                metrics=sections['metrics'],
                timeline=sections['timeline'],
                budget_breakdown=sections['budget_breakdown']
            )

            message = (
                f"Campaign '{sections['campaign_name']}' generated for segment '{segment}'. "
                f"Objective: {objective}, Channel: {channel}, Duration: {duration_days} days."
            )

            return ToolResult(
                success=True,
                data={
                    'campaign_document': campaign_doc,
                    'sections': sections,
                    'parameters': {
                        'segment': segment,
                        'objective': objective,
                        'channel': channel,
                        'budget': budget,
                        'duration_days': duration_days
                    }
                },
                message=message,
                metadata={
                    'campaign_name': sections['campaign_name'],
                    'generated_at': datetime.now().isoformat()
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message=f"Campaign generation failed: {str(e)}"
            )

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "segment": {
                    "type": "string",
                    "description": "Target customer segment name"
                },
                "objective": {
                    "type": "string",
                    "description": "Campaign objective",
                    "enum": config.CAMPAIGN_OBJECTIVES
                },
                "channel": {
                    "type": "string",
                    "description": "Primary marketing channel",
                    "enum": config.CAMPAIGN_CHANNELS,
                    "default": "email"
                },
                "segment_data": {
                    "type": "object",
                    "description": "Segment profile data (size, avg_value, etc.)"
                },
                "budget": {
                    "type": "number",
                    "description": "Campaign budget in dollars"
                },
                "duration_days": {
                    "type": "integer",
                    "description": "Campaign duration in days",
                    "default": 30
                },
                "brand_guidelines": {
                    "type": "string",
                    "description": "Brand voice and style guidelines"
                }
            },
            "required": ["segment", "objective"]
        }
