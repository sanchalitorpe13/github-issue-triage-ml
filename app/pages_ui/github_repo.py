"""
GitHub Repository Triage & Analysis Page.
Allows users to input any GitHub repository, validate metadata, fetch authentic issues,
and run end-to-end ML classification, priority heuristics, and action recommendations.
"""
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from app.client import APIClientError, TriageAPIClient
from app.state import get_api_client
from app.ui.charts import (
    create_category_donut_chart,
    create_priority_bar_chart,
    render_category_chart,
    render_priority_chart
)
from app.ui.components import (
    render_category_badge,
    render_empty_state,
    render_priority_badge,
    render_status_pill,
    render_triage_result_card
)


def render_github_repo_page() -> None:
    """Renders the comprehensive GitHub Repository Triage page."""
    st.markdown('<div class="brand-title">🐙 GitHub Repository Analysis & Real-Time Triage</div>', unsafe_allow_html=True)
    st.markdown(
        "<p style='color: #94A3B8; font-size: 0.95rem; margin-bottom: 24px;'>"
        "Connect directly to any public or private GitHub repository to fetch authentic issues, "
        "execute the trained ML classifier, score priorities, and inspect maintenance recommendations."
        "</p>",
        unsafe_allow_html=True
    )

    client: TriageAPIClient = get_api_client()

    # Session storage for repo analysis
    if "validated_repo_info" not in st.session_state:
        st.session_state["validated_repo_info"] = None
    if "repo_triage_data" not in st.session_state:
        st.session_state["repo_triage_data"] = None

    # Section 1: Repository Input & Validation Card
    st.markdown(
        """
        <div class="card" style="margin-bottom: 20px;">
            <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 12px;">
                1. Repository Connection & Target Selection
            </div>
            <div style="color: #94A3B8; font-size: 0.85rem; margin-bottom: 16px;">
                Enter a GitHub URL (e.g. <code>https://github.com/pallets/flask</code>) or identifier (<code>owner/repo</code>).
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c_input, c_btn = st.columns([4, 1])
    with c_input:
        default_url = st.session_state.get("repo_target_url", "https://github.com/pallets/flask")
        repo_url_input = st.text_input(
            "GitHub Repository URL or Identifier",
            value=default_url,
            placeholder="e.g. https://github.com/pallets/flask or pallets/flask",
            label_visibility="collapsed"
        )
    with c_btn:
        validate_clicked = st.button("🔍 Validate Repo", use_container_width=True)

    if validate_clicked and repo_url_input:
        st.session_state["repo_target_url"] = repo_url_input.strip()
        with st.spinner("Connecting to GitHub REST API..."):
            try:
                info = client.validate_github_repo(repo_url_input.strip())
                st.session_state["validated_repo_info"] = info
                st.toast(f"Successfully connected to {info['full_name']}!", icon="✅")
            except APIClientError as e:
                st.session_state["validated_repo_info"] = None
                st.error(f"Validation Failed: {e.message}")

    # Display Validated Repo Metadata Card
    repo_info = st.session_state.get("validated_repo_info")
    if repo_info:
        st.markdown(
            f"""
            <div class="card" style="margin-bottom: 24px; border-color: rgba(56, 189, 248, 0.4);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div style="font-size: 1.15rem; font-weight: 700; color: #38BDF8;">
                        📁 <a href="{repo_info['html_url']}" target="_blank" style="color: #38BDF8; text-decoration: none;">{repo_info['full_name']}</a>
                    </div>
                    <div>
                        <span style="background: rgba(148, 163, 184, 0.15); color: #CBD5E1; padding: 4px 8px; border-radius: 4px; font-size: 0.75rem;">
                            {'🔒 Private' if repo_info.get('is_private') else '🌐 Public'}
                        </span>
                    </div>
                </div>
                <div style="color: #94A3B8; font-size: 0.88rem; margin-bottom: 14px;">
                    {repo_info.get('description') or 'No description provided.'}
                </div>
                <div style="display: flex; gap: 24px; font-size: 0.82rem; color: #E2E8F0; flex-wrap: wrap;">
                    <div>⭐ <strong>{repo_info.get('stars_count', 0):,}</strong> Stars</div>
                    <div>🍴 <strong>{repo_info.get('forks_count', 0):,}</strong> Forks</div>
                    <div>📋 <strong>{repo_info.get('open_issues_count', 0):,}</strong> Open Issues</div>
                    <div>💻 <strong>{repo_info.get('language') or 'N/A'}</strong></div>
                    <div>🌿 Default Branch: <code>{repo_info.get('default_branch', 'main')}</code></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Section 2: Analysis Configuration & Execution
    st.markdown(
        """
        <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 12px; margin-top: 10px;">
            2. Triage & Fetch Configuration
        </div>
        """,
        unsafe_allow_html=True
    )

    col_state, col_count, col_lbl, col_act = st.columns([1.5, 1.5, 2.5, 2])
    with col_state:
        state_filter = st.selectbox("Issue State", ["open", "closed", "all"], index=0)
    with col_count:
        max_count = st.slider("Max Issues", min_value=5, max_value=50, value=20, step=5)
    with col_lbl:
        labels_input = st.text_input("Label Filter (Optional)", placeholder="e.g. bug, core")
    with col_act:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        analyze_clicked = st.button("🚀 Analyze Repository", type="primary", use_container_width=True)

    if analyze_clicked:
        target = repo_url_input.strip() if repo_url_input else "pallets/flask"
        lbl_list = [l.strip() for l in labels_input.split(",") if l.strip()] if labels_input else None

        with st.spinner(f"Fetching and triaging up to {max_count} issues from {target}..."):
            try:
                triage_response = client.triage_github_repo(
                    repo_url=target,
                    state=state_filter,
                    max_issues=max_count,
                    labels=lbl_list
                )
                st.session_state["repo_triage_data"] = triage_response
                st.toast(f"Successfully analyzed {triage_response.get('total_triaged', 0)} issues!", icon="🎉")
            except APIClientError as e:
                st.error(f"Repository Triage Failed: {e.message}")

    # Section 3: Analysis Results Dashboard
    data: Optional[Dict[str, Any]] = st.session_state.get("repo_triage_data")

    if not data or not data.get("items"):
        if not analyze_clicked:
            render_empty_state(
                title="No Repository Triage Active",
                description="Validate a repository URL above and click 'Analyze Repository' to fetch live GitHub issues and run the intelligent triage engine.",
                icon="🐙"
            )
        return

    items: List[Dict[str, Any]] = data.get("items", [])
    total_triaged = data.get("total_triaged", len(items))
    avg_conf = data.get("average_confidence", 0.0)
    crit_count = data.get("critical_count", 0)
    high_count = data.get("high_priority_count", 0)

    st.markdown("<hr style='border-color: #1E293B; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="font-size: 1.2rem; font-weight: 700; color: #F8FAFC; margin-bottom: 6px;">
            📊 Triage Intelligence: {data.get('repository')}
        </div>
        <div style="color: #94A3B8; font-size: 0.85rem; margin-bottom: 20px;">
            Generated {total_triaged} structured ML assessments across issues in repository.
        </div>
        """,
        unsafe_allow_html=True
    )

    # Top Metrics Row
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            f"""
            <div class="card" style="text-align: center; padding: 16px;">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase;">Issues Analyzed</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #38BDF8;">{total_triaged}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            f"""
            <div class="card" style="text-align: center; padding: 16px;">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase;">Avg Confidence</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #818CF8;">{avg_conf * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m3:
        st.markdown(
            f"""
            <div class="card" style="text-align: center; padding: 16px;">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase;">Critical (P0)</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #EF4444;">{crit_count}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m4:
        st.markdown(
            f"""
            <div class="card" style="text-align: center; padding: 16px;">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase;">High Priority (P0+P1)</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #FB923C;">{high_count}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m5:
        st.markdown(
            f"""
            <div class="card" style="text-align: center; padding: 16px;">
                <div style="color: #94A3B8; font-size: 0.75rem; text-transform: uppercase;">Normal / Low (P2-P4)</div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #4ADE80;">{total_triaged - high_count}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 2 Charts Row
    ch1, ch2 = st.columns(2)
    chart_history = [item["triage_result"] for item in items if "triage_result" in item]
    with ch1:
        render_category_chart(chart_history)
    with ch2:
        render_priority_chart(chart_history)

    # Section 4: Interactive Issue Explorer
    st.markdown("<hr style='border-color: #1E293B; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="font-size: 1.1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 12px;">
            🔍 Interactive Issue Explorer & Filtering
        </div>
        """,
        unsafe_allow_html=True
    )

    f_col1, f_col2, f_col3, f_col4 = st.columns([3, 1.5, 1.5, 1.5])
    with f_col1:
        search_query = st.text_input("Filter by Keyword", placeholder="Search title or author...", label_visibility="collapsed")
    with f_col2:
        cat_filter = st.selectbox("Category", ["All", "Bug", "Feature", "Documentation", "Question"], index=0)
    with f_col3:
        prio_filter = st.selectbox("Priority", ["All", "P0", "P1", "P2", "P3", "P4"], index=0)
    with f_col4:
        state_tbl_filter = st.selectbox("State", ["All", "open", "closed"], index=0)

    # Filter items
    filtered_items = []
    for item in items:
        gh = item.get("github_issue", {})
        tr = item.get("triage_result", {})

        # Keyword match
        if search_query:
            q = search_query.lower()
            text_pool = f"{gh.get('title', '')} {gh.get('author', '')} {gh.get('body', '')}".lower()
            if q not in text_pool:
                continue

        # Category match
        if cat_filter != "All" and tr.get("predicted_category") != cat_filter:
            continue

        # Priority match
        if prio_filter != "All" and tr.get("priority", {}).get("level") != prio_filter:
            continue

        # State match
        if state_tbl_filter != "All" and gh.get("state") != state_tbl_filter:
            continue

        filtered_items.append(item)

    st.markdown(
        f"<div style='font-size: 0.85rem; color: #94A3B8; margin-bottom: 12px;'>"
        f"Displaying <strong>{len(filtered_items)}</strong> of {total_triaged} triaged issues."
        f"</div>",
        unsafe_allow_html=True
    )

    # Table View
    table_rows = []
    for item in filtered_items:
        gh = item.get("github_issue", {})
        tr = item.get("triage_result", {})
        table_rows.append({
            "#": gh.get("number", "-"),
            "Title": gh.get("title", ""),
            "Category": tr.get("predicted_category", ""),
            "Confidence": f"{float(tr.get('confidence', 0.0)) * 100:.1f}%",
            "Priority": f"{tr.get('priority', {}).get('level', '')} ({tr.get('priority', {}).get('score', 0)} pts)",
            "Severity": tr.get("severity", {}).get("level", ""),
            "Urgency": tr.get("urgency", {}).get("level", ""),
            "Author": gh.get("author", "unknown"),
            "State": gh.get("state", "open"),
            "Labels": ", ".join(gh.get("labels", [])[:3])
        })

    if table_rows:
        df = pd.DataFrame(table_rows)
        st.dataframe(df, use_container_width=True, height=280)

    # Section 5: Detailed Issue Inspection
    st.markdown("<hr style='border-color: #1E293B; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="font-size: 1.1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 12px;">
            📑 Deep-Dive Issue Inspection
        </div>
        """,
        unsafe_allow_html=True
    )

    issue_options = {
        f"#{it.get('github_issue', {}).get('number')} — {it.get('github_issue', {}).get('title')[:70]}": idx
        for idx, it in enumerate(filtered_items)
    }

    if not issue_options:
        st.info("No issues match the current filter criteria.")
        return

    selected_label = st.selectbox("Select Issue to Inspect:", list(issue_options.keys()))
    selected_idx = issue_options[selected_label]
    target_item = filtered_items[selected_idx]

    gh_issue = target_item.get("github_issue", {})
    triage_res = target_item.get("triage_result", {})

    # Issue Header Card with link
    st.markdown(
        f"""
        <div class="card" style="margin-bottom: 16px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="font-size: 1.1rem; font-weight: 700; color: #F8FAFC;">
                    Issue #{gh_issue.get('number')}: {gh_issue.get('title')}
                </div>
                <div>
                    <a href="{gh_issue.get('html_url')}" target="_blank" style="color: #38BDF8; font-size: 0.85rem; text-decoration: none;">
                        🔗 View on GitHub ↗
                    </a>
                </div>
            </div>
            <div style="font-size: 0.8rem; color: #94A3B8;">
                Opened by <strong>@{gh_issue.get('author')}</strong> &bull; Comments: {gh_issue.get('comments_count', 0)} &bull; State: <code>{gh_issue.get('state')}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Render Complete Triage Result Card
    render_triage_result_card(triage_res)

    # Raw Original Issue Body Accordion
    with st.expander("📄 View Original GitHub Issue Description / Body"):
        st.code(gh_issue.get("body") or "No description text provided.", language="markdown")
