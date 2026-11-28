"""
Backlog Risk & Bottleneck Detection Engine.
Identifies critical blockers, stale issues, discussion deadlocks, triage deficits,
and category imbalances with supporting evidence and prescriptive actions.
"""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from src.triage_ml.analytics.schema import BacklogRisk


def detect_backlog_risks(
    items: List[Dict[str, Any]],
    now_dt: Optional[datetime] = None
) -> List[BacklogRisk]:
    """
    Analyzes issue backlog to surface operational bottlenecks and risks.

    Args:
        items: List of issues or paired triage items.
        now_dt: Optional reference timestamp.

    Returns:
        List[BacklogRisk]: Detected risk items ordered by severity.
    """
    if not items:
        return []

    now = now_dt or datetime.now(timezone.utc)
    risks: List[BacklogRisk] = []

    # Aggregation containers
    p0_issues = []
    p1_issues = []
    stale_issues = []
    discussion_bottlenecks = []
    unlabelled_issues = []
    empty_desc_issues = []
    category_counts: Dict[str, List[Any]] = {}

    for item in items:
        if "github_issue" in item and "triage_result" in item:
            gh = item.get("github_issue") or {}
            tr = item.get("triage_result") or {}
        else:
            tr = item
            gh = item.get("metadata", {}) or item

        issue_id = gh.get("number") or gh.get("id") or tr.get("issue_id", "unknown")
        state = str(gh.get("state", "open")).lower()
        p_lvl = tr.get("priority", {}).get("level", "P2")
        cat = tr.get("predicted_category", "Bug")

        # 1. Critical & High Priority Backlog
        if state == "open":
            if p_lvl == "P0":
                p0_issues.append(issue_id)
            elif p_lvl == "P1":
                p1_issues.append(issue_id)

            # Category tracking for open issues
            category_counts.setdefault(cat, []).append(issue_id)

            # 2. Stale Issues
            c_str = gh.get("created_at")
            if c_str:
                try:
                    dt = datetime.fromisoformat(str(c_str).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if (now - dt).days > 60:
                        stale_issues.append(issue_id)
                except Exception:
                    pass

            # 3. Discussion Bottleneck (>= 8 comments still unresolved)
            cmts = int(gh.get("comments_count", gh.get("comments", 0)) or 0)
            if cmts >= 8:
                discussion_bottlenecks.append(issue_id)

        # 4. Missing Labels
        raw_lbls = gh.get("labels", [])
        clean_lbls = [l for l in raw_lbls if (isinstance(l, str) and l.strip()) or (isinstance(l, dict) and l.get("name"))]
        if not clean_lbls:
            unlabelled_issues.append(issue_id)

        # 5. Empty / Incomplete Descriptions
        body = str(gh.get("body", "") or "").strip()
        if len(body) < 25:
            empty_desc_issues.append(issue_id)

    # Risk 1: Critical (P0) Unresolved Blockers
    if p0_issues:
        risks.append(BacklogRisk(
            risk_id="RISK-01-CRITICAL-BLOCKER",
            risk_type="Critical Blocker Backlog",
            severity="Critical",
            affected_count=len(p0_issues),
            affected_issue_ids=p0_issues,
            explanation=f"{len(p0_issues)} issue(s) classified as P0 Critical with immediate risk of service disruption or data loss.",
            supporting_data={"issue_ids": p0_issues, "target_sla": "2-4 hours"},
            suggested_action="Immediately assign lead on-call engineers to investigate root causes and deploy hotfixes."
        ))

    # Risk 2: High Priority (P1) Accumulation
    if len(p1_issues) >= 2:
        risks.append(BacklogRisk(
            risk_id="RISK-02-HIGH-PRIORITY-ACCUMULATION",
            risk_type="High-Priority Accumulation",
            severity="High",
            affected_count=len(p1_issues),
            affected_issue_ids=p1_issues,
            explanation=f"{len(p1_issues)} major defect(s) or regressions pending without resolution.",
            supporting_data={"issue_ids": p1_issues, "target_sla": "8-24 hours"},
            suggested_action="Schedule high-priority bug bash or dedicate sprint capacity to clear pending P1 items."
        ))

    # Risk 3: Stale Issues
    if stale_issues:
        risks.append(BacklogRisk(
            risk_id="RISK-03-STALE-BACKLOG",
            risk_type="Stale Unresolved Issues",
            severity="Medium",
            affected_count=len(stale_issues),
            affected_issue_ids=stale_issues,
            explanation=f"{len(stale_issues)} open issue(s) created over 60 days ago remain unclosed.",
            supporting_data={"threshold_days": 60, "stale_issue_ids": stale_issues},
            suggested_action="Conduct a backlog refinement session to close obsolete reports or request author follow-ups."
        ))

    # Risk 4: Discussion Deadlock
    if discussion_bottlenecks:
        risks.append(BacklogRisk(
            risk_id="RISK-04-DISCUSSION-DEADLOCK",
            risk_type="Discussion Deadlock / High Churn",
            severity="Medium",
            affected_count=len(discussion_bottlenecks),
            affected_issue_ids=discussion_bottlenecks,
            explanation=f"{len(discussion_bottlenecks)} open issue(s) have accumulated 8+ comments without a consensus or merge.",
            supporting_data={"issues": discussion_bottlenecks},
            suggested_action="Maintainer intervention required to make an architectural decision and unblock the thread."
        ))

    # Risk 5: Triage Deficit (Missing Labels)
    if len(unlabelled_issues) >= 3 and (len(unlabelled_issues) / len(items)) >= 0.25:
        risks.append(BacklogRisk(
            risk_id="RISK-05-TRIAGE-DEFICIT",
            risk_type="Missing Label Metadata",
            severity="Low",
            affected_count=len(unlabelled_issues),
            affected_issue_ids=unlabelled_issues[:15],
            explanation=f"{len(unlabelled_issues)} issue(s) have zero community or triage labels applied.",
            supporting_data={"unlabelled_percentage": f"{(len(unlabelled_issues)/len(items))*100:.1f}%"},
            suggested_action="Apply the ML triage predictions as official GitHub labels to categorize the repository backlog."
        ))

    # Risk 6: Category Imbalance
    open_total = sum(len(ids) for ids in category_counts.values())
    if open_total >= 5:
        for cat, ids in category_counts.items():
            pct = len(ids) / open_total
            if pct >= 0.65 and len(ids) >= 4:
                risks.append(BacklogRisk(
                    risk_id=f"RISK-06-IMBALANCE-{cat.upper()}",
                    risk_type="Category Bottleneck Imbalance",
                    severity="Medium",
                    affected_count=len(ids),
                    affected_issue_ids=ids[:10],
                    explanation=f"{cat} reports account for {pct*100:.0f}% of the active open backlog ({len(ids)} of {open_total} issues).",
                    supporting_data={"dominant_category": cat, "percentage": f"{pct*100:.1f}%"},
                    suggested_action=f"Allocate focused developer bandwidth specifically to the {cat} backlog to alleviate concentration."
                ))

    # Sort risks by severity: Critical > High > Medium > Low
    severity_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    risks.sort(key=lambda r: severity_order.get(r.severity, 4))
    return risks
