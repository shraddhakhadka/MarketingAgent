"""
SQL Query Tool - Natural language to SQL translation and execution
"""
from typing import Any, Dict, Optional
import pandas as pd
from sqlalchemy import create_engine, text
from openai import OpenAI

from .base_tool import BaseTool, ToolResult
import config


class SQLQueryTool(BaseTool):
    """Tool for executing natural language queries against the database"""

    def __init__(self, database_url: Optional[str] = None):
        super().__init__(
            name="sql_query",
            description="Translate natural language query to SQL and execute against the database"
        )
        self.database_url = database_url or config.DATABASE_URL
        self.engine = create_engine(self.database_url)
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self._schema_cache = None

    def _get_database_schema(self) -> str:
        """Get database schema for context"""
        if self._schema_cache:
            return self._schema_cache

        with self.engine.connect() as conn:
            # Get table names
            tables = conn.execute(text(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )).fetchall()

            schema_parts = []
            for (table_name,) in tables:
                # Get column info
                columns = conn.execute(text(
                    f"PRAGMA table_info({table_name})"
                )).fetchall()

                col_defs = [f"  {col[1]} {col[2]}" for col in columns]
                schema_parts.append(
                    f"Table: {table_name}\n" + "\n".join(col_defs)
                )

            self._schema_cache = "\n\n".join(schema_parts)
            return self._schema_cache

    def _natural_language_to_sql(self, query: str) -> str:
        """Convert natural language query to SQL using LLM"""
        schema = self._get_database_schema()

        prompt = f"""You are a SQL expert. Convert the following natural language query to a valid SQLite SQL query.

Database Schema:
{schema}

Natural Language Query: {query}

Important:
- Return ONLY the SQL query, no explanations
- Use proper SQL syntax for SQLite
- Limit results to 1000 rows unless specified otherwise
- Use appropriate JOINs when querying multiple tables

SQL Query:"""

        response = self.client.responses.create(
            model=config.OPENAI_MODEL,
            input=prompt
        )

        sql = response.output_text.strip()
        # Clean up the SQL if it has markdown formatting
        if sql.startswith("```"):
            sql = sql.split("```")[1]
            if sql.startswith("sql"):
                sql = sql[3:]
        sql = sql.strip()

        return sql

    def execute(self, query: str, raw_sql: Optional[str] = None) -> ToolResult:
        """
        Execute a query against the database

        Args:
            query: Natural language query OR raw SQL if raw_sql is True
            raw_sql: If provided, execute this SQL directly instead of translating

        Returns:
            ToolResult with query results as DataFrame
        """
        try:
            # Get SQL query
            if raw_sql:
                sql = raw_sql
            else:
                sql = self._natural_language_to_sql(query)

            self.logger.info(f"Generated SQL: {sql}")

            # Execute query
            with self.engine.connect() as conn:
                df = pd.read_sql(sql, conn)

            # Format result summary
            if len(df) == 0:
                message = "Query executed successfully but returned no results"
            else:
                message = f"Query returned {len(df)} rows, {len(df.columns)} columns"

            return ToolResult(
                success=True,
                data=df,
                message=message,
                metadata={
                    "sql": sql,
                    "rows": len(df),
                    "columns": list(df.columns)
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message=f"SQL query failed: {str(e)}"
            )

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query to translate and execute"
                },
                "raw_sql": {
                    "type": "string",
                    "description": "Optional raw SQL to execute directly"
                }
            },
            "required": ["query"]
        }
