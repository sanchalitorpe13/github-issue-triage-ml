"""
Repository Intelligence & Advanced Analytics Page.
Integrates Repository Health Scores, time-series trends, backlog risk detections,
duplicate discovery, AI executive summaries, and exportable CSV/JSON reports.
Supports local session history, live GitHub repository triage data, and benchmark corpora.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from src.triage_ml.utils.logger import get_logger
from app.ui.charts import (
    render_category_chart,
    render_confidence_chart,
    render_priority_chart,
    render_trend_chart
)
from app.ui.components import (
    render_category_badge,
    render_empty_state,
    render_priority_badge
)
from src.triage_ml.analytics.health_score import calculate_repository_health_score
from src.triage_ml.analytics.metrics import calculate_issue_metrics
from src.triage_ml.analytics.risk_detector import detect_backlog_risks
from src.triage_ml.analytics.similarity import discover_similar_issues
from src.triage_ml.analytics.summary_generator import (
    generate_executive_summary,
    generate_repository_recommendations
)
from src.triage_ml.analytics.trends import calculate_trend_analysis

logger = get_logger("analytics_ui")


@st.cache_data
def _load_benchmark_sample_data() -> List[Dict[str, Any]]:
    """Loads curated sample issues from data/sample_issues.json."""
    sample_path = Path(__file__).resolve().parent.parent.parent / "data" / "sample_issues.json"
    if sample_path.exists():
        try:
            with open(sample_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def render_analytics_page() -> None:
    """Renders the comprehensive Repository Intelligence & Analytics view."""
    st.markdown('<div class="brand-title">📈 Repository Intelligence & Advanced Analytics</div>', unsafe_allow_html=True)
    st.markdown(
        "<p style='color: #94A3B8; font-size: 0.95rem; margin-bottom: 20px;'>"
        "Comprehensive health scoring, time-series inflow/closure trajectories, bottleneck detection, "
        "duplicate discovery, and actionable AI-driven repository insights."
        "</p>",
        unsafe_allow_html=True
    )

    # 1. Dataset Source Selector
    repo_triage_data = st.session_state.get("repo_triage_data")
    session_history = st.session_state.get("session_history", [])
    benchmark_samples = _load_benchmark_sample_data()

    source_options = {}
    if repo_triage_data and repo_triage_data.get("items"):
        repo_name = repo_triage_data.get("repository", "Live GitHub Repo")
        source_options[f"🐙 Live GitHub Triage ({repo_name} — {len(repo_triage_data['items'])} issues)"] = "github_triage"
    if session_history:
        source_options[f"⚡ Active Session History ({len(session_history)} issues)"] = "session"
    if benchmark_samples:
        source_options[f"📂 Curated Benchmark Corpus ({len(benchmark_samples)} open-source issues)"] = "benchmark"

    if not source_options:
        render_empty_state(
            title="No Issue Data Available for Intelligence Analysis",
            description="Run issue triage via the Issue Analyzer or analyze a live GitHub repository to unlock repository intelligence, health scoring, and trend forecasting.",
            icon="📊"
        )
        return

    # Source Selection Bar
    c_src, c_exp = st.columns([3, 1.5])
    with c_src:
        selected_source_label = st.selectbox("Select Analytics Dataset Source:", list(source_options.keys()))
        source_key = source_options[selected_label := selected_source_label]

    # Resolve active dataset items
    if source_key == "github_triage":
        active_items = repo_triage_data.get("items", [])
        active_repo_name = repo_triage_data.get("repository", "GitHub Repository")
    elif source_key == "session":
        active_items = session_history
        active_repo_name = "Active Session"
    else:
        active_items = benchmark_samples
        active_repo_name = "Curated Benchmark Corpus"

    if not active_items:
        st.warning("Selected dataset is empty.")
        return

    # 2. Compute Analytics Engines
    metrics = calculate_issue_metrics(active_items)
    health = calculate_repository_health_score(active_items)
    risks = detect_backlog_risks(active_items)
    trends = calculate_trend_analysis(active_items)
    similar_issues = discover_similar_issues(active_items)
    recs = generate_repository_recommendations(metrics, risks, similar_issues)
    summary = generate_executive_summary(active_repo_name, metrics, health, risks, trends, recs)

    # 3. Export Bar
    with c_exp:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        # Prepare CSV & JSON downloads
        export_rows = []
        for item in active_items:
            gh = item.get("github_issue") or item.get("metadata") or item
            tr = item.get("triage_result") or item
            export_rows.append({
                "Issue_ID": gh.get("number") or gh.get("id") or tr.get("issue_id", ""),
                "Title": gh.get("title") or tr.get("title", ""),
                "Category": tr.get("predicted_category", ""),
                "Confidence": f"{float(tr.get('confidence', 0.0)) * 100:.1f}%",
                "Priority": tr.get("priority", {}).get("level", ""),
                "Severity": tr.get("severity", {}).get("level", ""),
                "Urgency": tr.get("urgency", {}).get("level", ""),
                "State": gh.get("state", "open"),
                "Author": gh.get("author", "unknown"),
                "Comments": gh.get("comments_count", gh.get("comments", 0)) or 0
            })
        export_df = pd.DataFrame(export_rows)
        csv_data = export_df.to_csv(index=False)
        json_data = json.dumps(active_items, indent=2, default=str)

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            st.download_button(
                "📥 CSV",
                data=csv_data,
                file_name=f"{active_repo_name.replace('/', '_')}_analytics.csv",
                mime="text/csv",
                use_container_width=True
            )
        with btn_c2:
            st.download_button(
                "📥 JSON",
                data=json_data,
                file_name=f"{active_repo_name.replace('/', '_')}_intelligence.json",
                mime="application/json",
                use_container_width=True
            )

    # 4. Top Repository Health Score & AI Executive Summary Card
    st.markdown("<hr style='border-color: #1E293B; margin: 20px 0;'>", unsafe_allow_html=True)

    h_col1, h_col2 = st.columns([1.5, 2.5])

    # Health Badge Colors
    status_colors = {
        "Healthy": "#4ADE80",
        "Moderate Risk": "#38BDF8",
        "Needs Attention": "#FBBF24",
        "Critical": "#EF4444"
    }
    badge_color = status_colors.get(health.classification, "#38BDF8")

    with h_col1:
        st.markdown(
            f"""
            <div class="card" style="text-align: center; border-color: {badge_color}; height: 100%;">
                <div style="font-size: 0.85rem; color: #94A3B8; text-transform: uppercase; font-weight: 600;">
                    Repository Health Score
                </div>
                <div style="font-size: 3.2rem; font-weight: 800; color: {badge_color}; margin: 8px 0;">
                    {health.score}<span style="font-size: 1.5rem; color: #94A3B8;">/100</span>
                </div>
                <div style="display: inline-block; padding: 4px 12px; border-radius: 9999px; font-weight: 700; font-size: 0.85rem; background: rgba(255,255,255,0.08); color: {badge_color};">
                    {health.classification.upper()}
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 14px;">
                    {health.summary}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with h_col2:
        st.markdown(
            f"""
            <div class="card" style="height: 100%;">
                <div style="font-size: 1.05rem; font-weight: 700; color: #F8FAFC; margin-bottom: 8px;">
                    🧠 AI Executive Briefing
                </div>
                <div style="font-size: 0.9rem; color: #CBD5E1; line-height: 1.5; margin-bottom: 14px;">
                    {summary.narrative}
                </div>
                <div style="display: flex; gap: 16px; font-size: 0.8rem; color: #94A3B8; flex-wrap: wrap;">
                    <div>📊 Trajectory: <strong>{trends.backlog_status}</strong></div>
                    <div>🎯 Critical Concerns: <strong>{len(summary.critical_concerns)}</strong></div>
                    <div>✨ Positive Indicators: <strong>{len(summary.positive_indicators)}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Health Factors Breakdown
    with st.expander("🔍 View Health Score Factor Deductions & Breakdown"):
        f_cols = st.columns(len(health.factors) if health.factors else 1)
        for idx, f in enumerate(health.factors):
            c = f_cols[idx % len(f_cols)]
            color = "#4ADE80" if f.score_impact >= 0 else ("#EF4444" if f.status == "Critical" else "#FB923C")
            with c:
                st.markdown(
                    f"""
                    <div style="background: rgba(30, 41, 59, 0.5); padding: 10px; border-radius: 6px; border-left: 3px solid {color}; margin-bottom: 8px;">
                        <div style="font-size: 0.75rem; color: #94A3B8;">{f.name}</div>
                        <div style="font-size: 1.1rem; font-weight: 700; color: {color};">
                            {f.score_impact:+d} pts
                        </div>
                        <div style="font-size: 0.75rem; color: #CBD5E1;">{f.metric_value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # 5. Core Metric Summary Cards
    st.markdown("<hr style='border-color: #1E293B; margin: 24px 0;'>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        st.metric("Total Issues", metrics.total_issues)
    with m2:
        st.metric("Open Backlog", metrics.open_issues)
    with m3:
        st.metric("Critical (P0)", metrics.critical_issues)
    with m4:
        st.metric("High Priority (P1)", metrics.priority_distribution.get("P1", 0))
    with m5:
        st.metric("Urgent (Imm/High)", metrics.urgent_issues)
    with m6:
        st.metric("Avg Confidence", f"{metrics.avg_confidence * 100:.1f}%")

    # 6. Distributions & Time-Series Trends Row
    st.markdown("<h4 style='color: #F8FAFC; margin-top: 24px;'>📊 Backlog Distributions & Lifecycle Trends</h4>", unsafe_allow_html=True)
    d_col1, d_col2 = st.columns(2)

    chart_history = [
        item.get("triage_result", item)
        for item in active_items
        if "triage_result" in item or "predicted_category" in item
    ]
    with d_col1:
        render_category_chart(chart_history)
    with d_col2:
        render_priority_chart(chart_history)

    # Time-Series Trend Line Chart
    if trends.has_historical_data:
        st.markdown("<h5 style='color: #E2E8F0; margin-top: 16px;'>⏱️ Time-Series Backlog Trajectory</h5>", unsafe_allow_html=True)
        render_trend_chart([p.model_dump() for p in trends.time_points])
        st.caption(f"Status: **{trends.backlog_status}** &mdash; {trends.summary}")
    else:
        st.info("ℹ️ Time-series trend chart requires issues with valid historical timestamps.")

    # 7. Backlog Risks & Bottleneck Detection
    st.markdown("<hr style='border-color: #1E293B; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color: #F8FAFC;'>🚨 Backlog Bottlenecks & Operational Risks</h4>", unsafe_allow_html=True)

    if not risks:
        st.success("✅ Zero critical bottlenecks detected. Backlog is operating within expected parameters.")
    else:
        for r in risks:
            border_color = "#EF4444" if r.severity == "Critical" else ("#FB923C" if r.severity == "High" else "#38BDF8")
            with st.expander(f"⚠️ [{r.severity.upper()}] {r.risk_type} ({r.affected_count} issues affected)", expanded=(r.severity in ["Critical", "High"])):
                st.markdown(f"**Explanation:** {r.explanation}")
                st.markdown(f"**Action Required:** <span style='color: #38BDF8;'>{r.suggested_action}</span>", unsafe_allow_html=True)
                if r.affected_issue_ids:
                    st.caption(f"Affected Issue IDs: {', '.join(str(x) for x in r.affected_issue_ids[:15])}")

    # 8. Related Issues & Duplicate Discovery
    st.markdown("<hr style='border-color: #1E293B; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color: #F8FAFC;'>🔗 Related Issues & Potential Duplicate Discovery</h4>", unsafe_allow_html=True)

    if not similar_issues:
        st.info("No issues exceed the similarity threshold (>= 65%). Issue reports appear distinct and well-partitioned.")
    else:
        sim_cols = st.columns(min(len(similar_issues), 3))
        for idx, pair in enumerate(similar_issues[:6]):
            col = sim_cols[idx % len(sim_cols)]
            is_dup = pair.match_type == "Potential Duplicate"
            tag_color = "#EF4444" if is_dup else "#60A5FA"
            with col:
                st.markdown(
                    f"""
                    <div class="card" style="margin-bottom: 12px; border-left: 3px solid {tag_color};">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                            <span style="font-size: 0.75rem; font-weight: 700; color: {tag_color};">{pair.match_type.upper()}</span>
                            <span style="font-size: 0.75rem; color: #94A3B8;">{pair.similarity_score * 100:.0f}% Match</span>
                        </div>
                        <div style="font-size: 0.85rem; font-weight: 600; color: #F8FAFC; margin-bottom: 2px;">
                            #{pair.issue_a_id}: {pair.issue_a_title[:45]}...
                        </div>
                        <div style="font-size: 0.85rem; font-weight: 600; color: #CBD5E1; margin-bottom: 6px;">
                            #{pair.issue_b_id}: {pair.issue_b_title[:45]}...
                        </div>
                        <div style="font-size: 0.75rem; color: #94A3B8;">
                            Shared terms: <code>{', '.join(pair.shared_terms[:3])}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # 9. Strategic Actionable Recommendations
    st.markdown("<hr style='border-color: #1E293B; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color: #F8FAFC;'>📋 Strategic Repository Recommendations</h4>", unsafe_allow_html=True)

    for rec in recs:
        p_badge = render_priority_badge(rec.priority)
        st.markdown(
            f"""
            <div class="card" style="margin-bottom: 12px; border-left: 4px solid #38BDF8;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <div style="font-size: 1rem; font-weight: 700; color: #F8FAFC;">{rec.title}</div>
                    <div>{p_badge}</div>
                </div>
                <div style="font-size: 0.85rem; color: #CBD5E1; margin-bottom: 6px;"><strong>Why:</strong> {rec.reason}</div>
                <div style="font-size: 0.85rem; color: #38BDF8; margin-bottom: 6px;"><strong>Next Step:</strong> {rec.recommended_action}</div>
                <div style="font-size: 0.75rem; color: #94A3B8;">Evidence: {rec.evidence}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 10. Filterable Issue Ledger
    st.markdown("<hr style='border-color: #1E293B; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color: #F8FAFC;'>📑 Filterable Issue Ledger & Data Table</h4>", unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    with f1:
        cat_filter = st.selectbox("Filter Category", ["All", "Bug", "Feature", "Documentation", "Question"], key="an_cat")
    with f2:
        prio_filter = st.selectbox("Filter Priority", ["All", "P0", "P1", "P2", "P3", "P4"], key="an_prio")
    with f3:
        state_filter = st.selectbox("Filter State", ["All", "open", "closed"], key="an_state")

    filtered_df = export_df.copy()
    if cat_filter != "All":
        filtered_df = filtered_df[filtered_df["Category"] == cat_filter]
    if prio_filter != "All":
        filtered_df = filtered_df[filtered_df["Priority"] == prio_filter]
    if state_filter != "All":
        filtered_df = filtered_df[filtered_df["State"] == state_filter]

    st.caption(f"Showing {len(filtered_df)} of {len(export_df)} issues.")
    st.dataframe(filtered_df, use_container_width=True, height=300)
