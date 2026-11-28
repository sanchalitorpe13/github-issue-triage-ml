"""
Issue Metrics Calculation Engine.
Aggregates state counts, ML category distributions, priority breakdowns,
severity/urgency distributions, comment averages, and data completeness metrics.
"""
from typing import Any, Dict, List
from src.triage_ml.analytics.schema import IssueMetrics


def calculate_issue_metrics(items: List[Dict[str, Any]]) -> IssueMetrics:
    """
    Computes comprehensive issue metrics from raw issues and triage results.

    Args:
        items: List of dictionaries. Each dictionary can either be a paired
               GitHubRepoTriageItem format ({"github_issue": ..., "triage_result": ...})
               or a flat triage result dict with metadata.

    Returns:
        IssueMetrics: Validated, aggregated metrics model.
    """
    if not items:
        return IssueMetrics()

    total = len(items)
    open_count = 0
    closed_count = 0
    unresolved_count = 0
    p0_count = 0
    p1_count = 0
    high_sev_count = 0
    urgent_count = 0

    cat_dist: Dict[str, int] = {"Bug": 0, "Feature": 0, "Documentation": 0, "Question": 0}
    prio_dist: Dict[str, int] = {"P0": 0, "P1": 0, "P2": 0, "P3": 0, "P4": 0}
    sev_dist: Dict[str, int] = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    urg_dist: Dict[str, int] = {"Immediate": 0, "High": 0, "Medium": 0, "Low": 0}
    state_dist: Dict[str, int] = {"open": 0, "closed": 0}
    label_counts: Dict[str, int] = {}

    total_comments = 0
    no_desc_count = 0
    no_labels_count = 0
    total_conf = 0.0

    for item in items:
        # Extract GitHub issue metadata and triage result
        if "github_issue" in item and "triage_result" in item:
            gh = item.get("github_issue") or {}
            tr = item.get("triage_result") or {}
        else:
            # Flat format
            tr = item
            gh = item.get("metadata", {}) or item

        # State parsing
        state = str(gh.get("state", "open")).lower()
        if state == "closed":
            closed_count += 1
            state_dist["closed"] = state_dist.get("closed", 0) + 1
        else:
            open_count += 1
            unresolved_count += 1
            state_dist["open"] = state_dist.get("open", 0) + 1

        # Category
        cat = tr.get("predicted_category", "Bug")
        cat_dist[cat] = cat_dist.get(cat, 0) + 1

        # Priority
        p_lvl = tr.get("priority", {}).get("level", "P2")
        prio_dist[p_lvl] = prio_dist.get(p_lvl, 0) + 1
        if p_lvl == "P0":
            p0_count += 1
        elif p_lvl == "P1":
            p1_count += 1

        # Severity
        s_lvl = tr.get("severity", {}).get("level", "Medium")
        sev_dist[s_lvl] = sev_dist.get(s_lvl, 0) + 1
        if s_lvl in ["Critical", "High"]:
            high_sev_count += 1

        # Urgency
        u_lvl = tr.get("urgency", {}).get("level", "Medium")
        urg_dist[u_lvl] = urg_dist.get(u_lvl, 0) + 1
        if u_lvl in ["Immediate", "High"]:
            urgent_count += 1

        # Confidence
        total_conf += float(tr.get("confidence", 0.0))

        # Comments
        total_comments += int(gh.get("comments_count", gh.get("comments", 0)) or 0)

        # Body completeness
        body_text = str(gh.get("body", "") or "").strip()
        if not body_text:
            no_desc_count += 1

        # Labels
        raw_lbls = gh.get("labels", [])
        clean_lbls = []
        for l in raw_lbls:
            if isinstance(l, dict) and "name" in l:
                clean_lbls.append(l["name"])
            elif isinstance(l, str):
                clean_lbls.append(l)

        if not clean_lbls:
            no_labels_count += 1
        else:
            for l in clean_lbls:
                label_counts[l] = label_counts.get(l, 0) + 1

    avg_comments = round(total_comments / total, 2) if total > 0 else 0.0
    avg_conf = round(total_conf / total, 4) if total > 0 else 0.0

    # Sort top 15 labels by frequency
    sorted_labels = dict(sorted(label_counts.items(), key=lambda x: x[1], reverse=True)[:15])

    return IssueMetrics(
        total_issues=total,
        open_issues=open_count,
        closed_issues=closed_count,
        unresolved_issues=unresolved_count,
        high_priority_issues=p0_count + p1_count,
        critical_issues=p0_count,
        high_severity_issues=high_sev_count,
        urgent_issues=urgent_count,
        category_distribution=cat_dist,
        priority_distribution=prio_dist,
        severity_distribution=sev_dist,
        urgency_distribution=urg_dist,
        state_distribution=state_dist,
        labels_distribution=sorted_labels,
        avg_comments_per_issue=avg_comments,
        issues_without_description=no_desc_count,
        issues_without_labels=no_labels_count,
        avg_confidence=avg_conf
    )
