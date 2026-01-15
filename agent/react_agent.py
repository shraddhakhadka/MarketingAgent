"""
ReAct Agent Implementation for MarketingAgent

Implements the Reason + Act paradigm for autonomous marketing task execution.
Reference: Yao et al. (2022) "ReAct: Synergizing Reasoning and Acting in Language Models"
"""
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import logging
import re

from openai import OpenAI

import config
from tools import (
    SQLQueryTool,
    RFMSegmentationTool,
    ChurnPredictionTool,
    CampaignGenerationTool,
    EmailGenerationTool,
    BudgetOptimizationTool
)
from tools.base_tool import BaseTool, ToolResult


logger = logging.getLogger(__name__)


class AgentState(Enum):
    """Current state of the agent"""
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ReasoningStep:
    """A single step in the ReAct reasoning trace"""
    step_number: int
    thought: Optional[str] = None
    action: Optional[str] = None
    action_params: Optional[Dict[str, Any]] = None
    observation: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'step': self.step_number,
            'thought': self.thought,
            'action': self.action,
            'action_params': self.action_params,
            'observation': self.observation,
            'timestamp': self.timestamp.isoformat()
        }

    def to_trace_string(self) -> str:
        """Format step for inclusion in prompt context"""
        parts = []
        if self.thought:
            parts.append(f"[THOUGHT {self.step_number}] {self.thought}")
        if self.action:
            params_str = json.dumps(self.action_params) if self.action_params else ""
            parts.append(f"[ACTION {self.step_number}] {self.action}({params_str})")
        if self.observation:
            # Truncate long observations - increased limit for better context
            obs = self.observation
            if len(obs) > 2000:
                obs = obs[:2000] + "... [truncated]"
            parts.append(f"[OBSERVATION {self.step_number}] {obs}")
        return "\n".join(parts)


class MarketingAgent:
    """
    ReAct-based marketing agent for autonomous campaign execution.

    The agent follows the Thought-Action-Observation loop:
    1. THOUGHT: Reason about the current state and what to do next
    2. ACTION: Select and execute a tool
    3. OBSERVATION: Process the result and update context
    """

    SYSTEM_PROMPT = """You are MarketingAgent, an autonomous AI marketing assistant that uses the ReAct (Reason + Act) framework to accomplish marketing objectives.

## Your Capabilities
You have access to the following tools:
{tool_descriptions}

## Available Data
You have access to a SQLite database with the following tables:

### customers_telco (7,043 rows) - Telco customer data for churn analysis
Columns: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn

### customers_retail (4,372 rows) - Aggregated retail customer data
Columns: CustomerID, total_orders, total_revenue, first_purchase, last_purchase, total_items, country

### transactions (805,549 rows) - Retail transaction data
Columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, Price, CustomerID, Country, TotalAmount

## Tool Tips
- predict_churn: Can be called with no parameters - it will auto-load telco data from the database
- rfm_segment: Use for customer segmentation based on Recency, Frequency, Monetary values
- sql_query: Use SQLite syntax (e.g., date('now','-30 days') not DATE_SUB)

## ReAct Framework
For each step, you must:
1. THINK: Analyze the current situation and decide what to do next
2. ACT: Choose a tool and specify parameters
3. OBSERVE: The system will show you the results

## Response Format
Always respond in this exact format:

THOUGHT: [Your reasoning about the current situation and what to do next]
ACTION: [tool_name]
PARAMS: {{"param1": "value1", "param2": "value2"}}

OR, if you have completed the objective:

THOUGHT: [Your final analysis]
FINAL_ANSWER: [Your complete response to the objective]

## Guidelines
- Use the schema information above - don't waste steps querying table structures
- Break complex objectives into smaller steps
- Use tools sequentially, building on previous observations
- If a tool fails, try an alternative approach
- IMPORTANT: If data appears truncated in observations, work with the data you have - do NOT retry the same query. The visible data is sufficient for analysis.
- Be efficient: once you have the key information, proceed to FINAL_ANSWER
- Provide specific, actionable recommendations
- When you have enough information to answer, use FINAL_ANSWER

## Current Context
{context}
"""

    def __init__(
        self,
        tools: Optional[List[BaseTool]] = None,
        model: str = None,
        max_iterations: int = None,
        verbose: bool = True
    ):
        """
        Initialize the MarketingAgent.

        Args:
            tools: List of tools available to the agent
            model: OpenAI model to use
            max_iterations: Maximum reasoning steps
            verbose: Whether to print reasoning traces
        """
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = model or config.OPENAI_MODEL
        self.max_iterations = max_iterations or config.MAX_ITERATIONS
        self.verbose = verbose

        # Initialize default tools if none provided
        self.tools = {}
        if tools:
            for tool in tools:
                self.tools[tool.name] = tool
        else:
            self._init_default_tools()

        # State tracking
        self.state = AgentState.IDLE
        self.reasoning_trace: List[ReasoningStep] = []
        self.context: Dict[str, Any] = {}

    def _init_default_tools(self):
        """Initialize the default marketing tools"""
        default_tools = [
            SQLQueryTool(),
            RFMSegmentationTool(),
            ChurnPredictionTool(),
            CampaignGenerationTool(),
            EmailGenerationTool(),
            BudgetOptimizationTool()
        ]
        for tool in default_tools:
            self.tools[tool.name] = tool

    def _get_tool_descriptions(self) -> str:
        """Generate tool descriptions for the system prompt"""
        descriptions = []
        for name, tool in self.tools.items():
            schema = tool.get_schema()
            params = schema.get('properties', {})
            param_str = ", ".join([
                f"{p}: {info.get('type', 'any')}"
                for p, info in params.items()
            ])
            descriptions.append(
                f"- {name}({param_str}): {tool.description}"
            )
        return "\n".join(descriptions)

    def _build_prompt(self, objective: str) -> str:
        """Build the system prompt with current context"""

        # Build context from reasoning trace
        trace_str = ""
        if self.reasoning_trace:
            trace_str = "\n\n## Previous Steps\n"
            trace_str += "\n\n".join([
                step.to_trace_string() for step in self.reasoning_trace
            ])

        context = f"Objective: {objective}{trace_str}"

        return self.SYSTEM_PROMPT.format(
            tool_descriptions=self._get_tool_descriptions(),
            context=context
        )

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse the LLM response to extract thought, action, and params"""

        result = {
            'thought': None,
            'action': None,
            'params': None,
            'final_answer': None
        }

        # Extract THOUGHT
        thought_match = re.search(
            r'THOUGHT:\s*(.+?)(?=ACTION:|FINAL_ANSWER:|$)',
            response,
            re.DOTALL | re.IGNORECASE
        )
        if thought_match:
            result['thought'] = thought_match.group(1).strip()

        # Check for FINAL_ANSWER
        final_match = re.search(
            r'FINAL_ANSWER:\s*(.+?)$',
            response,
            re.DOTALL | re.IGNORECASE
        )
        if final_match:
            result['final_answer'] = final_match.group(1).strip()
            return result

        # Extract ACTION
        action_match = re.search(
            r'ACTION:\s*(\w+)',
            response,
            re.IGNORECASE
        )
        if action_match:
            result['action'] = action_match.group(1).strip()

        # Extract PARAMS - use greedy match and find balanced braces
        params_match = re.search(
            r'PARAMS:\s*(\{.*\})',
            response,
            re.DOTALL | re.IGNORECASE
        )
        if params_match:
            # Extract the JSON by finding balanced braces
            params_str = params_match.group(1)
            # Find the balanced closing brace
            brace_count = 0
            end_pos = 0
            for i, char in enumerate(params_str):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_pos = i + 1
                        break
            if end_pos > 0:
                params_str = params_str[:end_pos]

            try:
                result['params'] = json.loads(params_str)
            except json.JSONDecodeError:
                # Try to fix common JSON issues
                # Replace single quotes with double quotes
                params_str = params_str.replace("'", '"')
                try:
                    result['params'] = json.loads(params_str)
                except:
                    result['params'] = {}

        return result

    def _execute_action(self, action: str, params: Dict[str, Any]) -> str:
        """Execute a tool action and return the observation"""

        if action not in self.tools:
            return f"Error: Unknown tool '{action}'. Available tools: {list(self.tools.keys())}"

        tool = self.tools[action]

        # Check required parameters
        schema = tool.get_schema()
        required_params = schema.get('required', [])
        if required_params and not params:
            return f"Error: Tool '{action}' requires parameters: {required_params}. Please provide PARAMS in the correct format."

        missing_params = [p for p in required_params if p not in (params or {})]
        if missing_params:
            return f"Error: Tool '{action}' missing required parameters: {missing_params}. Required: {required_params}"

        # Execute tool
        result = tool(**params) if params else tool()

        # Format observation
        if result.success:
            # Summarize data if it's a DataFrame
            if hasattr(result.data, 'to_string'):
                data_summary = result.data.head(10).to_string()
                if len(result.data) > 10:
                    data_summary += f"\n... ({len(result.data)} total rows)"
                observation = f"{result.message}\n\nData:\n{data_summary}"
            elif isinstance(result.data, dict):
                # Summarize dict data - increased limit for better context
                observation = f"{result.message}\n\nData: {json.dumps(result.data, indent=2, default=str)[:3000]}"
            else:
                observation = f"{result.message}\n\nData: {str(result.data)[:3000]}"
        else:
            observation = f"Error: {result.message}"

        return observation

    def run(
        self,
        objective: str,
        context: Optional[Dict[str, Any]] = None,
        step_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """
        Run the agent to accomplish an objective.

        Args:
            objective: The marketing objective to accomplish
            context: Optional context data (e.g., loaded DataFrames)
            step_callback: Optional callback function for streaming updates
                          Called with (step_num, thought, action, action_params, observation)

        Returns:
            Dictionary with final answer, reasoning trace, and metadata
        """
        self.state = AgentState.IDLE
        self.reasoning_trace = []
        self.context = context or {}

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"OBJECTIVE: {objective}")
            print(f"{'='*60}\n")

        for iteration in range(self.max_iterations):
            # THINK
            self.state = AgentState.THINKING
            prompt = self._build_prompt(objective)

            # Combine system prompt and user message for the responses API
            full_input = f"{prompt}\n\nUser: Continue working on the objective. Current step: {iteration + 1}"

            response = self.client.responses.create(
                model=self.model,
                input=full_input
            )

            llm_response = response.output_text
            parsed = self._parse_response(llm_response)

            # Create reasoning step
            step = ReasoningStep(
                step_number=iteration + 1,
                thought=parsed['thought']
            )

            if self.verbose and parsed['thought']:
                print(f"[THOUGHT {iteration + 1}] {parsed['thought']}\n")

            # Check for final answer
            if parsed['final_answer']:
                step.observation = "Task completed"
                self.reasoning_trace.append(step)
                self.state = AgentState.COMPLETED

                # Call callback for final step
                if step_callback:
                    step_callback(iteration + 1, parsed['thought'], None, None, "Task completed")

                if self.verbose:
                    print(f"[FINAL ANSWER]\n{parsed['final_answer']}\n")

                return {
                    'success': True,
                    'answer': parsed['final_answer'],
                    'trace': [s.to_dict() for s in self.reasoning_trace],
                    'steps': len(self.reasoning_trace),
                    'objective': objective
                }

            # ACT
            if parsed['action']:
                self.state = AgentState.ACTING
                step.action = parsed['action']
                step.action_params = parsed['params'] or {}

                if self.verbose:
                    print(f"[ACTION {iteration + 1}] {parsed['action']}({json.dumps(step.action_params)})\n")

                # OBSERVE
                self.state = AgentState.OBSERVING
                observation = self._execute_action(
                    parsed['action'],
                    parsed['params'] or {}
                )
                step.observation = observation

                # Call callback with step info
                if step_callback:
                    step_callback(iteration + 1, parsed['thought'], parsed['action'], step.action_params, observation)

                if self.verbose:
                    obs_preview = observation[:500] + "..." if len(observation) > 500 else observation
                    print(f"[OBSERVATION {iteration + 1}] {obs_preview}\n")

            self.reasoning_trace.append(step)

        # Max iterations reached
        self.state = AgentState.FAILED
        return {
            'success': False,
            'answer': "Maximum iterations reached without completing the objective.",
            'trace': [s.to_dict() for s in self.reasoning_trace],
            'steps': len(self.reasoning_trace),
            'objective': objective
        }

    def add_tool(self, tool: BaseTool):
        """Add a custom tool to the agent"""
        self.tools[tool.name] = tool

    def get_trace(self) -> List[Dict[str, Any]]:
        """Get the reasoning trace as a list of dictionaries"""
        return [step.to_dict() for step in self.reasoning_trace]

    def reset(self):
        """Reset the agent state"""
        self.state = AgentState.IDLE
        self.reasoning_trace = []
        self.context = {}
