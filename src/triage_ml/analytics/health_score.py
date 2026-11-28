"""
Repository Health Score Engine.
Computes an explainable 0 to 100 score based on critical blockers, priority composition,
backlog freshness, label completeness, and issue description quality.
"""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from src.triage_ml.analytics.schema import HealthFactor, RepositoryHealthScore
from src.triage_ml.analytics.metrics import calculate_issue_metrics


def calculate_repository_health_score(
    items: List[Dict[str, Any]],
    now_dt: Optional[datetime] = None
) -> RepositoryHealthScore:
    """
    Computes explainable 0-100 repository health score with granular factor breakdowns.

    Args:
        items: List of issues or paired triage results.
        now_dt: Optional reference timestamp for staleness calculations.

    Returns:
        RepositoryHealthScore: Overall score, classification, and factor details.
    """
    if not items:
        return RepositoryHealthScore(
            score=100,
            classification="Healthy",
            is_confident=False,
            confidence_reason="No issues submitted for health scoring.",
            factors=[],
            summary="No issues provided. Clean empty state."
        )

    metrics = calculate_issue_metrics(items)
    total = metrics.total_issues
    now = now_dt or datetime.now(timezone.utc)

    score = 100
    factors: List[HealthFactor] = []

    # 1. Critical (P0) Unresolved Issues Factor (-12 pts per issue, max -36)
    crit_count = metrics.critical_issues
    if crit_count > 0:
        deduction = min(36, crit_count * 12)
        score -= deduction
        factors.append(HealthFactor(
            name="Critical Blockers (P0)",
            score_impact=-deduction,
            status="Critical" if crit_count > 1 else "Warning",
            description=f"{crit_count} critical issue(s) detected affecting system stability or production.",
            metric_value=f"{crit_count} P0 issues"
        ))
    else:
        factors.append(HealthFactor(
            name="Critical Blockers (P0)",
            score_impact=0,
            status="Good",
            description="Zero critical P0 blockers in the active backlog.",
            metric_value="0 P0 issues"
        ))

    # 2. High-Priority (P1) Issues Factor (-5 pts per issue, max -20)
    p1_count = metrics.priority_distribution.get("P1", 0)
    if p1_count > 0:
        deduction = min(20, p1_count * 5)
        score -= deduction
        factors.append(HealthFactor(
            name="High Priority Backlog (P1)",
            score_impact=-deduction,
            status="Warning" if p1_count >= 2 else "Good",
            description=f"{p1_count} high-priority regression(s) or major feature defects pending.",
            metric_value=f"{p1_count} P1 issues"
        ))
    else:
        factors.append(HealthFactor(
            name="High Priority Backlog (P1)",
            score_impact=0,
            status="Good",
            description="Zero high-priority P1 issues.",
            metric_value="0 P1 issues"
        ))

    # 3. Staleness Factor (Open issues created > 60 days ago, -3 pts each, max -15)
    stale_count = 0
    for item in items:
        gh = item.get("github_issue") or item.get("metadata") or item
        state = str(gh.get("state", "open")).lower()
        if state == "open" and gh.get("created_at"):
            try:
                c_str = str(gh.get("created_at")).replace("Z", "+00:00")
                dt = datetime.fromisoformat(c_str)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age_days = (now - dt).days
                if age_days > 60:
                    stale_count += 1
            except Exception:
                pass

    if stale_count > 0:
        deduction = min(15, stale_count * 3)
        score -= deduction
        factors.append(HealthFactor(
            name="Stale Issue Accumulation",
            score_impact=-deduction,
            status="Warning",
            description=f"{stale_count} open issue(s) older than 60 days without resolution.",
            metric_value=f"{stale_count} stale issues"
        ))
    else:
        factors.append(HealthFactor(
            name="Backlog Freshness",
            score_impact=0,
            status="Good",
            description="No stale unresolved issues older than 60 days.",
            metric_value="0 stale issues"
        ))

    # 4. Label Completeness Factor
    unlabelled_pct = (metrics.issues_without_labels / total) * 100 if total > 0 else 0
    if unlabelled_pct > 50:
        score -= 15
        factors.append(HealthFactor(
            name="Triage Label Coverage",
            score_impact=-15,
            status="Critical",
            description=f"{unlabelled_pct:.0f}% of issues lack category or module labels.",
            metric_value=f"{unlabelled_pct:.0f}% unlabelled"
        ))
    elif unlabelled_pct > 25:
        score -= 8
        factors.append(HealthFactor(
            name="Triage Label Coverage",
            score_impact=-8,
            status="Warning",
            description=f"{unlabelled_pct:.0f}% of issues lack labels.",
            metric_value=f"{unlabelled_pct:.0f}% unlabelled"
        ))
    else:
        factors.append(HealthFactor(
            name="Triage Label Coverage",
            score_impact=0,
            status="Good",
            description="Healthy label coverage across incoming issues.",
            metric_value=f"{100 - unlabelled_pct:.0f}% labelled"
        ))

    # 5. Issue Description Quality Factor
    empty_desc_pct = (metrics.issues_without_description / total) * 100 if total > 0 else 0
    if empty_desc_pct > 25:
        score -= 10
        factors.append(HealthFactor(
            name="Issue Report Quality",
            score_impact=-10,
            status="Warning",
            description=f"{empty_desc_pct:.0f}% of issues have missing or empty descriptions.",
            metric_value=f"{empty_desc_pct:.0f}% empty body"
        ))
    else:
        factors.append(HealthFactor(
            name="Issue Report Quality",
            score_impact=0,
            status="Good",
            description="High descriptive quality; majority of issues contain reproduction details.",
            metric_value="Adequate detail"
        ))

    # 6. Resolution Velocity Bonus
    if total >= 5 and metrics.closed_issues / total >= 0.50:
        score += 8
        factors.append(HealthFactor(
            name="Resolution Velocity",
            score_impact=+8,
            status="Good",
            description="Healthy resolution rate (>50% closed issues in sample).",
            metric_value=f"{(metrics.closed_issues / total) * 100:.0f}% resolved"
        ))

    # Clamp bounds strictly between 0 and 100
    final_score = max(0, min(100, score))

    # Classify tier
    if final_score >= 80:
        classification = "Healthy"
    elif final_score >= 60:
        classification = "Moderate Risk"
    elif final_score >= 40:
        classification = "Needs Attention"
    else:
        classification = "Critical"

    # Confidence check
    is_confident = total >= 3
    conf_reason = "" if is_confident else "Insufficient sample size (< 3 issues). Maintain at least 3 triaged issues for statistical confidence."

    summary = (
        f"Repository Health Score is {final_score}/100 ({classification}). "
        f"{'No critical blockers detected.' if crit_count == 0 else f'Action needed on {crit_count} P0 blocker(s).'}"
    )

    return RepositoryHealthScore(
        score=final_score,
        classification=classification,
        is_confident=is_confident,
        confidence_reason=conf_reason,
        factors=factors,
        summary=summary
    )
