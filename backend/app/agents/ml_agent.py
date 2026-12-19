"""ML agent: Isolation Forest anomaly scoring + a leak-free, cross-validated delay-risk model.

Design notes (so the numbers are defensible in an interview):
  * The classifier predicts `is_delayed` ONLY from information known when the order is placed
    (region, carrier, segment, month, promised_days, discount, basket size, order value).
    actual_days is deliberately excluded: is_delayed is defined from it, so including it is leakage.
  * Metrics are 5-fold stratified cross-validated; risk-by-lane uses out-of-fold predictions.
  * Isolation Forest flags a fixed 5% tail (contamination=0.05) by construction, so the *count*
    is not a finding; the ranking and which cohorts dominate it are.
"""
import os
import re
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.agents.state import CopilotState
from app.db.session import get_active_engine, get_active_source, json_safe

FEATURE_QUERY = """
SELECT o.order_id, o.region, o.carrier, o.discount_pct,
       CAST(strftime('%m', o.order_date) AS INTEGER) AS order_month,
       c.segment AS customer_segment,
       sr.promised_days, sr.actual_days, sr.is_delayed, sr.is_returned,
       COUNT(oi.item_id) AS n_items,
       COALESCE(SUM(oi.revenue), 0) AS order_revenue,
       COALESCE(SUM(oi.profit), 0)  AS order_profit
FROM orders o
JOIN shipments_returns sr ON sr.order_id = o.order_id
JOIN customers c ON c.customer_id = o.customer_id
LEFT JOIN order_items oi ON oi.order_id = o.order_id
GROUP BY o.order_id, o.region, o.carrier, o.discount_pct, o.order_date, c.segment,
         sr.promised_days, sr.actual_days, sr.is_delayed, sr.is_returned
"""
CATEGORICAL = ["region", "carrier", "customer_segment"]
NUMERIC = ["order_month", "promised_days", "discount_pct", "n_items", "order_revenue"]

_CACHE: dict = {}


def _cache_key(slice_sig: tuple = ()):
    url = get_active_source().get("url", "")
    path = url.replace("sqlite:///", "", 1)
    return (url, os.path.getmtime(path), slice_sig) if os.path.exists(path) else None


def _extract_slice_filters(question: str, df: pd.DataFrame) -> tuple[list[str], list[str]]:
    q_low = (question or "").lower()
    has_term = lambda val: bool(re.search(rf"\b{re.escape(str(val).lower())}\b", q_low))
    carriers = [str(c) for c in df["carrier"].dropna().unique() if has_term(c)]
    regions = [str(r) for r in df["region"].dropna().unique() if has_term(r)]
    return carriers, regions


def _analyse(df: pd.DataFrame, question: str = "") -> dict:
    # ---- 1. anomaly detection on order economics + delivery outcome ---------------------
    df = df.copy()
    df["margin_pct"] = np.where(df["order_revenue"] > 0, 100.0 * df["order_profit"] / df["order_revenue"], 0.0)
    df["delay_days"] = df["actual_days"] - df["promised_days"]
    iso_features = df[["discount_pct", "order_revenue", "margin_pct", "delay_days"]]
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    df["anomaly_flag"] = (iso.fit_predict(iso_features) == -1).astype(int)
    df["anomaly_score"] = np.round(-iso.decision_function(iso_features), 4)
    anomalies = df[df["anomaly_flag"] == 1]
    cohorts = (
        anomalies.groupby(["region", "carrier"]).size().rename("anomalous_orders").reset_index()
        .merge(df.groupby(["region", "carrier"]).size().rename("orders").reset_index(), on=["region", "carrier"])
        .assign(anomaly_rate_pct=lambda d: (100.0 * d.anomalous_orders / d.orders).round(1))
        .sort_values("anomaly_rate_pct", ascending=False).head(3)
    )

    # ---- 2. delay-risk classifier (no leakage, cross-validated) ----------------------------
    y = df["is_delayed"].astype(int)
    result = {"delay_base_rate_pct": round(100.0 * float(y.mean()), 1)}
    if y.nunique() > 1 and y.value_counts().min() >= 10:
        X = pd.get_dummies(df[CATEGORICAL + NUMERIC], columns=CATEGORICAL, drop_first=False).astype(float)
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, oof))
        clf.fit(X, y)
        importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
        df["delay_risk"] = oof
        lanes = (
            df.groupby(["region", "carrier"])
            .agg(
                orders=("order_id", "count"),
                actual_late_pct=("is_delayed", lambda s: round(100 * s.mean(), 1)),
                predicted_risk_pct=("delay_risk", lambda s: round(100 * s.mean(), 1)),
            )
            .reset_index()
            .sort_values("predicted_risk_pct", ascending=False)
            .head(3)
        )
        top3_list = [
            {"feature": str(feat), "importance": round(float(val), 3)}
            for feat, val in importances.head(3).items()
        ]
        result.update({
            "delay_risk_roc_auc_cv": round(auc, 3),
            "cv_folds": 5,
            "model_features": CATEGORICAL + NUMERIC,
            "top_3_features": top3_list,
            "feature_importances": {k: round(float(v), 3) for k, v in importances.head(6).items()},
            "highest_delay_risk_lanes": lanes.to_dict(orient="records"),
        })
    else:
        result["classifier_note"] = "Not enough delayed/on-time examples to train a classifier."

    # ---- 3. explicit slice & global scope reporting -------------------------------------
    matched_carriers, matched_regions = _extract_slice_filters(question, df)
    slice_df = df.copy()
    if matched_carriers:
        slice_df = slice_df[slice_df["carrier"].isin(matched_carriers)]
    if matched_regions:
        slice_df = slice_df[slice_df["region"].isin(matched_regions)]

    is_filtered = bool(matched_carriers or matched_regions)
    analysis_scope = (
        f"filtered_slice (carriers={matched_carriers or ['ALL']}, regions={matched_regions or ['ALL']}); "
        "model trained globally across all orders"
        if is_filtered
        else "global (all carriers and regions)"
    )

    top = anomalies.sort_values("anomaly_score", ascending=False).head(10)
    result.update({
        "analysis_scope": analysis_scope,
        "scope_note": (
            "Trained globally on the default Enterprise Ops schema (synthetic demo data). "
            "Slice metrics below reflect the requested filter subset if one was specified."
        ),
        "slice_filters": {"carriers": matched_carriers, "regions": matched_regions},
        "slice_orders_count": int(len(slice_df)),
        "slice_actual_delay_rate_pct": round(100.0 * float(slice_df["is_delayed"].mean()), 2) if len(slice_df) else None,
        "slice_return_rate_pct": round(100.0 * float(slice_df["is_returned"].mean()), 2) if len(slice_df) else None,
        "slice_predicted_delay_risk_pct": (
            round(100.0 * float(slice_df["delay_risk"].mean()), 2)
            if ("delay_risk" in slice_df.columns and len(slice_df))
            else None
        ),
        "isolation_forest_contamination": 0.05,
        "flagged_tail_count": int(len(anomalies)),
        "total_orders_evaluated": int(len(df)),
        "anomaly_cohorts": cohorts.to_dict(orient="records"),
        "top_anomalous_orders": top[
            ["order_id", "region", "carrier", "order_revenue", "margin_pct", "discount_pct", "delay_days", "anomaly_score"]
        ]
        .round(2)
        .to_dict(orient="records"),
    })
    return result


def run_ml_analytics(state: CopilotState) -> dict:
    t0 = time.perf_counter()
    traces = list(state.get("trace_steps") or [])
    question = state.get("standalone_question") or state.get("question") or ""
    try:
        with get_active_engine().connect() as conn:
            df = pd.read_sql_query(FEATURE_QUERY, conn)
        if len(df) < 100:
            raise ValueError("need at least 100 orders")
        carriers, regions = _extract_slice_filters(question, df)
        key = _cache_key((tuple(carriers), tuple(regions)))
        if key and key in _CACHE:
            insights, cached = _CACHE[key], True
        else:
            insights, cached = json_safe(_analyse(df, question=question)), False
            if key:
                _CACHE[key] = insights
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        traces.append({
            "agent": "ML Anomaly & Risk Agent",
            "status": "completed",
            "duration_ms": elapsed,
            "detail": (
                f"{'cached; ' if cached else ''}scope={insights['analysis_scope']}; "
                f"flagged {insights['flagged_tail_count']} tail orders; "
                f"delay ROC-AUC (5-fold CV)={insights.get('delay_risk_roc_auc_cv', 'n/a')}"
            ),
        })
        return {"ml_insights": insights, "trace_steps": traces}
    except Exception as exc:
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        traces.append({
            "agent": "ML Anomaly & Risk Agent",
            "status": "skipped",
            "duration_ms": elapsed,
            "detail": f"Skipped (needs the default orders/customers/shipments_returns schema): {exc}",
        })
        return {"ml_insights": {"note": f"ML agent skipped on this workspace: {exc}"}, "trace_steps": traces}


run_ml_analysis = run_ml_analytics  # backwards-compatible name