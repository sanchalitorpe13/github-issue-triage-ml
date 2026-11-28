"""
AI Executive Summary & Repository Recommendation Engine.
Produces deterministic, explainable maintainer summaries and strategic
repository-level recommendations grounded in calculated issue metrics and ML predictions.
"""
from typing import Any, Dict, List
from src.triage_ml.analytics.schema import (
    BacklogRisk,
    IssueMetrics,
    RepositoryExecutiveSummary,
    RepositoryHealthScore,
    RepositoryRecommendation,
    SimilarIssuePair,
    TrendAnalysis
)


def generate_repository_recommendations(
    metrics: IssueMetrics,
    risks: List[BacklogRisk],
    similar_issues: List[SimilarIssuePair]
) -> List[RepositoryRecommendation]:
    """
    Generates actionable, prioritized repository-level recommendations grounded in data.
    """
    recs: List[RepositoryRecommendation] = []

    # 1. Critical P0 Blocker Recommendation
    if metrics.critical_issues > 0:
        p0_risk = next((r for r in risks if r.risk_id == "RISK-01-CRITICAL-BLOCKER"), None)
        affected = p0_risk.affected_issue_ids if p0_risk else []
        recs.append(RepositoryRecommendation(
            title="Immediate Remediation of Critical (P0) Blockers",
            priority="P0",
            reason=f"{metrics.critical_issues} issue(s) are classified as critical blockers threatening system stability.",
            evidence=f"{metrics.critical_issues} issues with critical blast radius and active crash/outage signals.",
            recommended_action="Assign senior on-call engineers immediately. Reproduce issues in isolated environments and prepare urgent hotfix releases.",
            related_issues=affected
        ))

    # 2. High-Priority Regression Backlog
    p1_count = metrics.priority_distribution.get("P1", 0)
    if p1_count > 0:
        p1_risk = next((r for r in risks if r.risk_id == "RISK-02-HIGH-PRIORITY-ACCUMULATION"), None)
        affected = p1_risk.affected_issue_ids if p1_risk else []
        recs.append(RepositoryRecommendation(
            title="Clear Pending High-Priority (P1) Backlog",
            priority="P1",
            reason=f"{p1_count} high-priority regression(s) or major defects are pending without resolution.",
            evidence=f"High priority backlog represents {(p1_count / max(metrics.total_issues, 1)) * 100:.0f}% of tracked items.",
            recommended_action="Dedicate sprint capacity or schedule a bug bash to prevent regressions from spilling into subsequent releases.",
            related_issues=affected
        ))

    # 3. Duplicate Consolidation Recommendation
    duplicates = [p for p in similar_issues if p.match_type == "Potential Duplicate"]
    if duplicates:
        pair = duplicates[0]
        recs.append(RepositoryRecommendation(
            title="Consolidate Highly Similar Duplicate Reports",
            priority="P2",
            reason=f"Detected {len(duplicates)} potential duplicate pair(s) with high textual similarity (>= 82%).",
            evidence=f"Issue #{pair.issue_a_id} and #{pair.issue_b_id} share key terms: {', '.join(pair.shared_terms[:3])}.",
            recommended_action="Review potential duplicates and cross-link or close redundant threads to focus developer discussions on a single canonical issue.",
            related_issues=[pair.issue_a_id, pair.issue_b_id]
        ))

    # 4. Stale Issue Pruning Recommendation
    stale_risk = next((r for r in risks if r.risk_id == "RISK-03-STALE-BACKLOG"), None)
    if stale_risk:
        recs.append(RepositoryRecommendation(
            title="Perform Stale Backlog Refinement",
            priority="P2",
            reason=f"{stale_risk.affected_count} open issue(s) older than 60 days have received no recent resolution.",
            evidence=f"{stale_risk.affected_count} issues exceed 60-day threshold without closure.",
            recommended_action="Add stale lifecycle automation or ask original authors whether the reported defects persist in current releases.",
            related_issues=stale_risk.affected_issue_ids[:5]
        ))

    # 5. Triage Label Coverage Recommendation
    if metrics.issues_without_labels > 0 and (metrics.issues_without_labels / max(metrics.total_issues, 1)) >= 0.25:
        recs.append(RepositoryRecommendation(
            title="Apply Triage Predictions to Unlabelled Backlog",
            priority="P3",
            reason=f"{metrics.issues_without_labels} issue(s) currently lack category or component labels.",
            evidence=f"{(metrics.issues_without_labels / metrics.total_issues) * 100:.0f}% of issues are unlabelled.",
            recommended_action="Adopt automated GitHub label tagging using the ML predicted categories ('Bug', 'Feature', 'Documentation', 'Question').",
            related_issues=[]
        ))

    # Default fallback recommendation if repository is clean
    if not recs:
        recs.append(RepositoryRecommendation(
            title="Maintain Current Triage Cadence",
            priority="P3",
            reason="Backlog is well-organized with zero active critical blockers.",
            evidence=f"{metrics.total_issues} total issues analyzed; clean backlog state.",
            recommended_action="Continue daily triage workflows and maintain current response SLAs.",
            related_issues=[]
        ))

    return recs


def generate_executive_summary(
    repository_name: str,
    metrics: IssueMetrics,
    health: RepositoryHealthScore,
    risks: List[BacklogRisk],
    trends: TrendAnalysis,
    recs: List[RepositoryRecommendation]
) -> RepositoryExecutiveSummary:
    """
    Synthesizes a cohesive, professional executive briefing of repository maintenance status.
    """
    repo_display = repository_name or "Repository"

    # Identify dominant categories
    sorted_cats = sorted(metrics.category_distribution.items(), key=lambda x: x[1], reverse=True)
    dominant_cats = [
        f"{c} ({(cnt / max(metrics.total_issues, 1)) * 100:.0f}%)"
        for c, cnt in sorted_cats if cnt > 0
    ]

    # Critical concerns
    critical_concerns: List[str] = []
    if metrics.critical_issues > 0:
        critical_concerns.append(f"{metrics.critical_issues} P0 Critical issue(s) requiring immediate hotfix attention.")
    if metrics.high_priority_issues > metrics.critical_issues:
        p1 = metrics.high_priority_issues - metrics.critical_issues
        critical_concerns.append(f"{p1} P1 High-priority regression(s) pending in active backlog.")
    for r in risks:
        if r.severity in ["Critical", "High"] and r.explanation not in critical_concerns:
            critical_concerns.append(r.explanation)

    # Positive indicators
    positives: List[str] = []
    if metrics.critical_issues == 0:
        positives.append("Zero critical P0 blockers in active issue stream.")
    if metrics.avg_confidence >= 0.70:
        positives.append(f"High ML classification confidence ({metrics.avg_confidence * 100:.1f}% avg).")
    if metrics.closed_issues > 0 and (metrics.closed_issues / max(metrics.total_issues, 1)) >= 0.40:
        positives.append(f"Strong resolution velocity ({(metrics.closed_issues / metrics.total_issues) * 100:.0f}% closed).")
    if not positives:
        positives.append("System is actively cataloging and structuring backlog issues.")

    # Emerging patterns
    patterns: List[str] = []
    if trends.has_historical_data:
        patterns.append(f"Backlog trajectory is {trends.backlog_status.lower()}: {trends.summary}")
    if sorted_cats and sorted_cats[0][1] / max(metrics.total_issues, 1) >= 0.60:
        patterns.append(f"Heavy concentration in {sorted_cats[0][0]}s, indicating an area requiring dedicated technical focus.")
    if metrics.avg_comments_per_issue >= 4.0:
        patterns.append(f"High community engagement averaging {metrics.avg_comments_per_issue} comments per issue.")

    # Key actions
    key_actions = [r.title for r in recs[:3]]

    # Narrative construction
    narrative = (
        f"{repo_display} currently holds a Repository Health Score of **{health.score}/100** ({health.classification}). "
        f"Across **{metrics.total_issues}** analyzed issues, the backlog is primarily composed of {', '.join(dominant_cats[:2]) if dominant_cats else 'general issues'}. "
        f"{'Crucially, ' + critical_concerns[0] if critical_concerns else 'The repository currently maintains a stable operational posture with no immediate critical blockers.'} "
        f"Recommended immediate next step: **{key_actions[0] if key_actions else 'Maintain standard triage workflow'}**."
    )

    return RepositoryExecutiveSummary(
        overall_health=f"{health.score}/100 ({health.classification})",
        dominant_categories=dominant_cats,
        critical_concerns=critical_concerns,
        backlog_status=trends.backlog_status if trends.has_historical_data else "Active Backlog",
        emerging_patterns=patterns,
        positive_indicators=positives,
        key_actions=key_actions,
        narrative=narrative
    )
