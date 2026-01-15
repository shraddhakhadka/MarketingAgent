"""
Configuration settings for MarketingAgent
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-nano")
OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
OPENAI_MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "2000"))

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR}/marketing.db")

# Agent Configuration
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
TIMEOUT_SECONDS = int(os.getenv("TIMEOUT_SECONDS", "120"))

# RFM Configuration
RFM_RECENCY_BINS = [0, 30, 60, 90, 180, 365, float('inf')]
RFM_RECENCY_LABELS = [5, 4, 3, 2, 1, 0]  # Higher is better (more recent)
RFM_FREQUENCY_QUANTILES = 5
RFM_MONETARY_QUANTILES = 5

# Churn Model Configuration
CHURN_THRESHOLD = float(os.getenv("CHURN_THRESHOLD", "0.7"))
CHURN_MODEL_PATH = MODELS_DIR / "churn_model.json"

# Campaign Configuration
CAMPAIGN_CHANNELS = ["email", "sms", "push", "social", "display"]
CAMPAIGN_OBJECTIVES = ["acquisition", "retention", "reactivation", "upsell", "cross-sell"]

# Budget Optimization
MIN_BUDGET_PER_SEGMENT = 100
MAX_BUDGET_PER_SEGMENT = 100000

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
