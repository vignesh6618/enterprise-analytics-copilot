from langgraph.graph import END, StateGraph

from app.agents.ml_agent import run_ml_analytics
from app.agents.rag_agent import retrieve_policies
from app.agents.router import route_query
from app.agents.sql_agent import execute_sql_node, generate_sql
from app.agents.state import CopilotState
from app.agents.synthesizer import synthesize_answer
from app.agents.viz_agent import build_chart

MAX_SQL_RETRIES = 3


def _next_after_data(state: CopilotState) -> str:
    if state.get("needs_rag"):
        return "rag_retrieve"
    if state.get("needs_ml"):
        return "ml_analyze"
    return "synthesize"


def after_router(state: CopilotState) -> str:
    return "sql_generate" if state.get("needs_sql") else _next_after_data(state)


def after_sql_exec(state: CopilotState) -> str:
    if state.get("sql_error") and state.get("sql_retries", 0) < MAX_SQL_RETRIES:
        return "sql_generate"
    if state.get("needs_chart") and state.get("table_data"):
        return "viz_build"
    return _next_after_data(state)


def after_viz(state: CopilotState) -> str:
    return _next_after_data(state)


def after_rag(state: CopilotState) -> str:
    return "ml_analyze" if state.get("needs_ml") else "synthesize"


def build_copilot_graph():
    wf = StateGraph(CopilotState)
    wf.add_node("router", route_query)
    wf.add_node("sql_generate", generate_sql)
    wf.add_node("sql_execute", execute_sql_node)
    wf.add_node("viz_build", build_chart)
    wf.add_node("rag_retrieve", retrieve_policies)
    wf.add_node("ml_analyze", run_ml_analytics)
    wf.add_node("synthesize", synthesize_answer)

    wf.set_entry_point("router")
    targets = {"sql_generate": "sql_generate", "viz_build": "viz_build", "rag_retrieve": "rag_retrieve",
               "ml_analyze": "ml_analyze", "synthesize": "synthesize"}
    wf.add_conditional_edges("router", after_router, targets)
    wf.add_edge("sql_generate", "sql_execute")
    wf.add_conditional_edges("sql_execute", after_sql_exec, targets)
    wf.add_conditional_edges("viz_build", after_viz, targets)
    wf.add_conditional_edges("rag_retrieve", after_rag, targets)
    wf.add_edge("ml_analyze", "synthesize")
    wf.add_edge("synthesize", END)
    return wf.compile()


build_analytics_graph = build_copilot_graph  # name used by main.py
copilot_app = build_copilot_graph()
