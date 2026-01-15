"""
FastAPI REST API Server for MarketingAgent

Provides endpoints for:
- Running marketing objectives
- Getting tool information
- Retrieving reasoning traces
"""
from typing import Any, Dict, List, Optional
from datetime import datetime
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import MarketingAgent
from data import DataLoader


# Pydantic models for API
class ObjectiveRequest(BaseModel):
    """Request model for running an objective"""
    objective: str = Field(..., description="The marketing objective to accomplish")
    max_iterations: int = Field(default=10, description="Maximum reasoning steps")
    verbose: bool = Field(default=False, description="Enable verbose output")


class ObjectiveResponse(BaseModel):
    """Response model for objective execution"""
    success: bool
    answer: str
    steps: int
    trace: List[Dict[str, Any]]
    execution_time_seconds: float


class ToolInfo(BaseModel):
    """Information about an available tool"""
    name: str
    description: str
    parameters: Dict[str, Any]


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    version: str


# Initialize FastAPI app
app = FastAPI(
    title="MarketingAgent API",
    description="REST API for autonomous marketing campaign execution using ReAct framework",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instance (lazy initialization)
_agent: Optional[MarketingAgent] = None
_data_loaded: bool = False


def get_agent() -> MarketingAgent:
    """Get or create the global agent instance"""
    global _agent, _data_loaded

    if _agent is None:
        _agent = MarketingAgent(verbose=False)

    if not _data_loaded:
        try:
            loader = DataLoader()
            telco_df = loader.load_telco_churn()
            retail_df = loader.load_uci_retail()
            loader.load_to_database(retail_df, telco_df)
            _data_loaded = True
        except Exception as e:
            print(f"Warning: Could not load datasets: {e}")

    return _agent


# API Endpoints
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health status"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )


@app.get("/tools", response_model=List[ToolInfo], tags=["Tools"])
async def list_tools():
    """List all available marketing tools"""
    agent = get_agent()

    tools = []
    for name, tool in agent.tools.items():
        tools.append(ToolInfo(
            name=name,
            description=tool.description,
            parameters=tool.get_schema()
        ))

    return tools


@app.get("/tools/{tool_name}", response_model=ToolInfo, tags=["Tools"])
async def get_tool(tool_name: str):
    """Get information about a specific tool"""
    agent = get_agent()

    if tool_name not in agent.tools:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")

    tool = agent.tools[tool_name]
    return ToolInfo(
        name=tool_name,
        description=tool.description,
        parameters=tool.get_schema()
    )


@app.post("/run", response_model=ObjectiveResponse, tags=["Agent"])
async def run_objective(request: ObjectiveRequest):
    """
    Run a marketing objective through the ReAct agent.

    The agent will:
    1. Analyze the objective
    2. Plan and execute steps using available tools
    3. Return the result with full reasoning trace
    """
    import time

    agent = get_agent()
    agent.max_iterations = request.max_iterations
    agent.verbose = request.verbose

    start_time = time.time()

    try:
        result = agent.run(request.objective)
        execution_time = time.time() - start_time

        return ObjectiveResponse(
            success=result.get('success', False),
            answer=result.get('answer', ''),
            steps=result.get('steps', 0),
            trace=result.get('trace', []),
            execution_time_seconds=round(execution_time, 2)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/churn", tags=["Analysis"])
async def analyze_churn(threshold: float = 0.7):
    """
    Run churn analysis on the loaded customer data.

    Returns customers at risk of churning above the specified threshold.
    """
    agent = get_agent()

    if 'predict_churn' not in agent.tools:
        raise HTTPException(status_code=500, detail="Churn prediction tool not available")

    result = agent.tools['predict_churn'].execute(threshold=threshold, return_all=True)

    if not result.success:
        raise HTTPException(status_code=500, detail=result.message)

    return {
        'success': True,
        'message': result.message,
        'high_risk_count': result.metadata.get('high_risk_count', 0),
        'risk_distribution': result.metadata.get('risk_distribution', {}),
        'data': result.data.head(100).to_dict(orient='records') if hasattr(result.data, 'to_dict') else None
    }


@app.post("/analyze/rfm", tags=["Analysis"])
async def analyze_rfm():
    """
    Run RFM segmentation analysis on the loaded transaction data.

    Returns customer segments based on Recency, Frequency, and Monetary value.
    """
    agent = get_agent()

    # Need to load retail data for RFM
    try:
        loader = DataLoader()
        retail_df = loader.load_uci_retail()

        result = agent.tools['rfm_segment'].execute(
            data=retail_df[['CustomerID', 'InvoiceDate', 'TotalAmount']],
            customer_id_col='CustomerID',
            date_col='InvoiceDate',
            amount_col='TotalAmount'
        )

        if not result.success:
            raise HTTPException(status_code=500, detail=result.message)

        segment_summary = result.data['segment_summary']

        return {
            'success': True,
            'message': result.message,
            'total_customers': result.metadata.get('total_customers', 0),
            'segments': result.metadata.get('segments', {}),
            'segment_summary': segment_summary.to_dict(orient='records') if hasattr(segment_summary, 'to_dict') else None
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/campaign/generate", tags=["Campaign"])
async def generate_campaign(
    segment: str,
    objective: str,
    channel: str = "email",
    budget: Optional[float] = None
):
    """
    Generate a marketing campaign for a specific segment.
    """
    agent = get_agent()

    result = agent.tools['generate_campaign'].execute(
        segment=segment,
        objective=objective,
        channel=channel,
        budget=budget
    )

    if not result.success:
        raise HTTPException(status_code=500, detail=result.message)

    return {
        'success': True,
        'message': result.message,
        'campaign': result.data
    }


# Run with: uvicorn api.server:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
