"""
Base Tool class for MarketingAgent tools
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Result from a tool execution"""
    success: bool
    data: Any
    message: str
    metadata: Optional[Dict[str, Any]] = None

    def to_observation(self) -> str:
        """Convert result to observation string for ReAct loop"""
        if self.success:
            return f"Success: {self.message}\nData: {self.data}"
        else:
            return f"Error: {self.message}"


class BaseTool(ABC):
    """Abstract base class for all marketing tools"""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.logger = logging.getLogger(f"tool.{name}")

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with given parameters"""
        pass

    @abstractmethod
    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for tool parameters"""
        pass

    def validate_params(self, **kwargs) -> bool:
        """Validate input parameters against schema"""
        # Basic validation - subclasses can override
        schema = self.get_schema()
        required = schema.get("required", [])
        for param in required:
            if param not in kwargs or kwargs[param] is None:
                return False
        return True

    def __call__(self, **kwargs) -> ToolResult:
        """Make tool callable"""
        self.logger.info(f"Executing {self.name} with params: {kwargs}")
        try:
            if not self.validate_params(**kwargs):
                return ToolResult(
                    success=False,
                    data=None,
                    message=f"Invalid parameters for {self.name}"
                )
            result = self.execute(**kwargs)
            self.logger.info(f"{self.name} completed: {result.success}")
            return result
        except Exception as e:
            self.logger.error(f"{self.name} failed: {str(e)}")
            return ToolResult(
                success=False,
                data=None,
                message=f"Tool execution failed: {str(e)}"
            )
