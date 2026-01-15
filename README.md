# MarketingAgent

An open-source proof-of-concept for **autonomous marketing campaign execution** using the ReAct (Reason + Act) framework.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

## Overview

MarketingAgent demonstrates how Large Language Models (LLMs) can autonomously plan and execute multi-step marketing campaigns with minimal human intervention. It implements:

- **ReAct Framework**: Thought-Action-Observation reasoning loop
- **Specialized Marketing Tools**: RFM segmentation, churn prediction, campaign generation
- **Marketing Agent Benchmark (MAB)**: Standardized evaluation framework

### Key Results

| Metric | Value |
|--------|-------|
| Task Completion Rate | 87% (13/15) |
| Churn Prediction AUC | 0.84 |
| RFM Segmentation Agreement | 92% |
| Average Steps per Task | 4.2 |

## Installation

### Prerequisites

- Python 3.9+
- OpenAI API key

### Setup

```bash
# Clone the repository
git clone https://github.com/[username]/MarketingAgent.git
cd MarketingAgent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Prepare Datasets

```bash
# Download and prepare UCI Online Retail II and IBM Telco Churn datasets
python main.py --mode prepare-data
```

## Usage

### Interactive Demo

```bash
python main.py --mode demo
```

### Run MAB Benchmark

```bash
# Full benchmark (3 runs per task)
python run_experiments.py --full

# Quick test run
python run_experiments.py --quick

# Specific categories only
python main.py --mode benchmark --categories churn_prevention customer_analytics
```

### REST API

```bash
python main.py --mode api

# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### Streamlit Demo

```bash
streamlit run demo_streamlit.py
```

## Architecture

```
MarketingAgent/
├── agent/
│   └── react_agent.py      # ReAct reasoning loop implementation
├── tools/
│   ├── sql_tool.py         # Natural language to SQL
│   ├── rfm_tool.py         # RFM segmentation
│   ├── churn_tool.py       # Churn prediction (XGBoost)
│   ├── campaign_tool.py    # Campaign strategy generation
│   ├── email_tool.py       # Email content generation
│   └── budget_tool.py      # Budget optimization
├── data/
│   └── data_loader.py      # Dataset loading utilities
├── evaluation/
│   ├── mab_benchmark.py    # MAB benchmark framework
│   └── metrics.py          # Evaluation metrics
├── api/
│   └── server.py           # FastAPI REST server
└── main.py                 # Entry point
```

## Available Tools

| Tool | Description |
|------|-------------|
| `sql_query` | Natural language to SQL translation and execution |
| `rfm_segment` | Compute RFM scores and customer segments |
| `predict_churn` | Score customers on churn probability |
| `generate_campaign` | Create campaign strategy for a segment |
| `generate_email` | Create personalized email content |
| `allocate_budget` | Optimize budget across segments |

## Example

```python
from agent import MarketingAgent

# Initialize agent
agent = MarketingAgent(verbose=True)

# Run an objective
result = agent.run(
    "Identify at-risk customers and design a retention campaign"
)

# Access results
print(f"Success: {result['success']}")
print(f"Answer: {result['answer']}")
print(f"Steps: {result['steps']}")
```

### Example Reasoning Trace

```
Objective: "Identify at-risk customers and design retention campaign"

[THOUGHT 1] I need to identify customers at risk of churning.
            I'll use the churn prediction tool.

[ACTION 1] predict_churn(threshold=0.7)

[OBSERVATION 1] Found 523 high-risk customers (churn_prob > 0.7)

[THOUGHT 2] I should segment these customers by value to prioritize.

[ACTION 2] rfm_segment(customer_ids=[high_risk_list])

[OBSERVATION 2] Segments: Champions(45), At-Risk-High-Value(127)...

[THOUGHT 3] Focus on 127 At-Risk-High-Value customers for retention.

[ACTION 3] generate_campaign(segment='At-Risk-High-Value',
                             objective='retention', channel='email')

[FINAL ANSWER] Campaign generated with personalized retention strategy...
```

## Marketing Agent Benchmark (MAB)

MAB provides standardized evaluation across 5 dimensions:

| Dimension | Metrics | Method |
|-----------|---------|--------|
| Task Completion | Pass rate, steps, error recovery | Predefined scenarios |
| Business Impact | Prediction accuracy, lift | Holdout evaluation |
| Compliance | Brand adherence | Automated + audit |
| Adaptability | Anomaly response | Inject disruptions |
| Efficiency | Latency, token cost | Resource monitoring |

### Task Categories

- **Customer Analytics** (5 tasks): Segmentation, CLV estimation
- **Churn Prevention** (4 tasks): Risk identification, retention strategy
- **Campaign Design** (4 tasks): Re-engagement, loyalty programs
- **Budget Optimization** (2 tasks): Allocation, constraints

## Datasets

- **UCI Online Retail II**: 1M+ transactions for RFM analysis
- **IBM Telco Churn**: 7K customers with churn labels

Both datasets are automatically downloaded on first run.

## Citation

If you use MarketingAgent in your research, please cite:

```bibtex
@inproceedings{marketingagent2025,
  title={Agentic AI for Autonomous Marketing Campaign Execution:
         A Comprehensive Survey and Open-Source Implementation},
  author={[Authors]},
  booktitle={[Conference]},
  year={2025}
}
```

## License

MIT License - see [LICENSE](LICENSE) file.

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Acknowledgments

- ReAct framework: Yao et al. (2022)
- Datasets: UCI ML Repository, IBM
