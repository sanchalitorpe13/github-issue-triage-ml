"""
Time-Series Trend Analysis Engine.
Analyzes issue creation and closure timestamps, calculates backlog growth/shrinkage,
and provides weekly or daily activity trajectories.
"""
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional
from src.triage_ml.analytics.schema import TimeTrendPoint, TrendAnalysis


def _parse_iso_date(date_str: Optional[str]) -> Optional[datetime]:
    """Safely parses ISO timestamp into datetime object, handling 'Z' suffix."""
    if not date_str or not isinstance(date_str, str):
        return None
    try:
        clean = date_str.strip().replace("Z", "+00:00")
        return datetime.fromisoformat(clean)
    except Exception:
        # Fallback to string slice parsing %Y-%m-%d
        try:
            return datetime.strptime(date_str[:10], "%Y-%m-%d")
        except Exception:
            return None


def calculate_trend_analysis(items: List[Dict[str, Any]], granularity: str = "weekly") -> TrendAnalysis:
    """
    Computes time-series trend analysis across issue lifecycle.

    Args:
        items: List of issues or paired triage items.
        granularity: "weekly" or "daily".

    Returns:
        TrendAnalysis: Aggregated chronological snapshots and backlog status.
    """
    if not items:
        return TrendAnalysis(
            has_historical_data=False,
            summary="No issues submitted for trend analysis."
        )

    # Buckets: period -> stats
    created_buckets: Dict[str, int] = defaultdict(int)
    closed_buckets: Dict[str, int] = defaultdict(int)
    p0_buckets: Dict[str, int] = defaultdict(int)
    p1_buckets: Dict[str, int] = defaultdict(int)

    valid_dates_count = 0

    for item in items:
        if "github_issue" in item and "triage_result" in item:
            gh = item.get("github_issue") or {}
            tr = item.get("triage_result") or {}
        else:
            tr = item
            gh = item.get("metadata", {}) or item

        created_dt = _parse_iso_date(gh.get("created_at") or tr.get("analyzed_at"))
        closed_dt = _parse_iso_date(gh.get("closed_at"))
        p_lvl = tr.get("priority", {}).get("level", "P2")

        if created_dt:
            valid_dates_count += 1
            if granularity == "daily":
                period = created_dt.strftime("%Y-%m-%d")
            else:
                period = f"{created_dt.isocalendar()[0]}-W{created_dt.isocalendar()[1]:02d}"

            created_buckets[period] += 1
            if p_lvl == "P0":
                p0_buckets[period] += 1
            elif p_lvl == "P1":
                p1_buckets[period] += 1

        if closed_dt:
            if granularity == "daily":
                c_period = closed_dt.strftime("%Y-%m-%d")
            else:
                c_period = f"{closed_dt.isocalendar()[0]}-W{closed_dt.isocalendar()[1]:02d}"
            closed_buckets[c_period] += 1

    # Check if sufficient chronological data exists
    all_periods = sorted(set(list(created_buckets.keys()) + list(closed_buckets.keys())))

    if valid_dates_count < 3 or len(all_periods) < 2:
        return TrendAnalysis(
            has_historical_data=False,
            granularity=granularity,
            backlog_status="Insufficient Data",
            summary="Insufficient historical date timestamps available (minimum 3 issues across 2 periods required)."
        )

    time_points: List[TimeTrendPoint] = []
    cumulative_backlog = 0

    for p in all_periods:
        c_count = created_buckets.get(p, 0)
        cl_count = closed_buckets.get(p, 0)
        net_delta = c_count - cl_count
        cumulative_backlog = max(0, cumulative_backlog + net_delta)

        time_points.append(TimeTrendPoint(
            period=p,
            created_count=c_count,
            closed_count=cl_count,
            net_backlog_delta=net_delta,
            cumulative_open=cumulative_backlog,
            p0_count=p0_buckets.get(p, 0),
            p1_count=p1_buckets.get(p, 0)
        ))

    # Evaluate trajectory
    first_window = time_points[0].cumulative_open
    last_window = time_points[-1].cumulative_open
    growth_rate = round((last_window - first_window) / max(first_window, 1), 2)

    if growth_rate > 0.15:
        status = "Growing"
        summary = f"Backlog is accumulating (+{growth_rate * 100:.0f}% increase over tracked periods). Inflow exceeds closure velocity."
    elif growth_rate < -0.15:
        status = "Shrinking"
        summary = f"Backlog is shrinking ({growth_rate * 100:.0f}% decrease). Maintainers are resolving issues faster than new reports arrive."
    else:
        status = "Stable"
        summary = "Backlog is stable with incoming issue creation closely balanced by resolutions."

    return TrendAnalysis(
        has_historical_data=True,
        granularity=granularity,
        time_points=time_points,
        backlog_growth_rate=growth_rate,
        backlog_status=status,
        summary=summary
    )
