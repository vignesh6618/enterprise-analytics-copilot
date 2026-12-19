import time
import pandas as pd
import plotly.express as px

from app.agents.state import CopilotState


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Object/string columns that are really numbers (e.g. because of NULLs) become numeric."""
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() and converted.notna().sum() == df[col].notna().sum():
                df[col] = converted
    return df


def _build_chart(state: CopilotState) -> dict:
    if not state.get("needs_chart") or not state.get("table_data"):
        return {"chart_json": None, "chart_type": None}

    df = _coerce_numeric(pd.DataFrame(state["table_data"]))
    if df.empty or len(df.columns) < 2:
        return {"chart_json": None, "chart_type": None}

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    non_numeric_cols = [c for c in df.columns if c not in numeric_cols]
    if not numeric_cols:
        return {"chart_json": None, "chart_type": None}

    if non_numeric_cols:
        x_col, y_col = non_numeric_cols[0], numeric_cols[0]
        y2_col = numeric_cols[1] if len(numeric_cols) > 1 else None
    else:  # all numeric: first column is the axis, second the measure
        x_col, y_col = numeric_cols[0], numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]
        y2_col = None
    color_col = non_numeric_cols[1] if len(non_numeric_cols) > 1 else None
    title = f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}"
    is_time = any(k in x_col.lower() for k in ["month", "date", "year", "quarter", "week"])

    ctype = (state.get("chart_type") or "none").lower()
    if ctype == "none":
        ctype = "line" if is_time else "bar"
    tpl = "plotly_white"

    if ctype in ("bar", "pie", "donut", "line") and non_numeric_cols and len(df) > 20:
        ranked = df.sort_values(y_col, ascending=False, na_position="last")
        top19 = ranked.head(19).copy()
        rest_sum = float(ranked.iloc[19:][y_col].fillna(0).sum())
        other_row = {col: None for col in df.columns}
        other_row[x_col] = "Other"
        other_row[y_col] = round(rest_sum, 2)
        if color_col:
            other_row[color_col] = "Other"
        df = pd.concat([top19, pd.DataFrame([other_row])], ignore_index=True)
        title = f"{title} (top 19 + Other)"
    elif ctype == "scatter" and len(df) > 500:
        df = df.sample(n=500, random_state=42)

    if ctype == "donut":
        fig = px.pie(df, names=x_col, values=y_col, hole=0.45, title=title, template=tpl)
        fig.update_traces(textposition="inside", textinfo="percent+label")
    elif ctype == "pie":
        fig = px.pie(df, names=x_col, values=y_col, title=title, template=tpl)
        fig.update_traces(textposition="inside", textinfo="percent+label")
    elif ctype == "scatter":
        fig = px.scatter(df, x=numeric_cols[0], y=y2_col or numeric_cols[0],
                         color=non_numeric_cols[0] if non_numeric_cols else None, title=title, template=tpl)
    elif ctype == "area":
        fig = px.area(df, x=x_col, y=y_col, color=color_col, title=title, template=tpl)
    elif ctype == "funnel":
        fig = px.funnel(df, x=y_col, y=x_col, color=color_col, title=title, template=tpl)
    elif ctype == "histogram":
        fig = px.histogram(df, x=y_col, color=non_numeric_cols[0] if non_numeric_cols else None,
                           title=title, template=tpl)
    elif ctype == "box":
        fig = px.box(df, x=x_col, y=y_col, color=color_col, title=title, template=tpl)
    elif ctype == "line":
        fig = px.line(df, x=x_col, y=y_col, color=color_col, markers=True, title=title, template=tpl)
    else:
        fig = px.bar(df, x=x_col, y=y_col, color=color_col, barmode="group", title=title, template=tpl)
        ctype = "bar"

    fig.update_layout(margin=dict(l=40, r=25, t=55, b=40), paper_bgcolor="#ffffff",
                      plot_bgcolor="#ffffff", font=dict(color="#0f172a"))
    return {"chart_json": fig.to_json(), "chart_type": ctype}


def build_chart(state: CopilotState) -> dict:
    t0 = time.perf_counter()
    traces = list(state.get("trace_steps") or [])
    try:
        res = _build_chart(state)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        if res.get("chart_json"):
            traces.append({
                "agent": "Visualization Agent",
                "status": "completed",
                "duration_ms": elapsed_ms,
                "detail": f"Built interactive {res['chart_type']} chart",
            })
        return {**res, "trace_steps": traces}
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        traces.append({
            "agent": "Visualization Agent",
            "status": "skipped",
            "duration_ms": elapsed_ms,
            "detail": f"Chart skipped due to error: {str(exc)[:100]}",
        })
        return {"chart_json": None, "chart_type": None, "trace_steps": traces}
