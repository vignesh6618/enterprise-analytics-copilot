from typing import Any, Dict, List, Optional, TypedDict


class CopilotState(TypedDict, total=False):
    question: str
    standalone_question: Optional[str]
    chat_history: Optional[List[Dict[str, str]]]
    collection_name: Optional[str]
    needs_sql: bool
    needs_chart: bool
    needs_rag: bool
    needs_ml: bool
    contains_write_request: bool
    chart_type: Optional[str]
    sql_query: Optional[str]
    sql_error: Optional[str]
    sql_retries: int
    sql_truncated: bool
    table_columns: Optional[List[str]]
    table_data: Optional[List[Dict[str, Any]]]
    chart_json: Optional[str]
    policy_docs: Optional[List[Dict[str, Any]]]
    ml_insights: Optional[Dict[str, Any]]
    trace_steps: Optional[List[Dict[str, Any]]]
    final_answer: Optional[str]
