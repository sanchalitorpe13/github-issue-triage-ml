"""
Advanced Analytics & Repository Intelligence REST Endpoints.
Exposes repository health scores, backlog risk detections, duplicate discovery,
executive summaries, and export capabilities (CSV / JSON).
"""
import csv
import io
import json
from typing import Any, Dict, List
from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_github_client, get_intelligence_engine, get_triage_engine
from app.schemas import AnalyticsReportRequest, ExportRequest, ExportResponse
from src.triage_ml.analytics.health_score import calculate_repository_health_score
from src.triage_ml.analytics.repository_intelligence import RepositoryIntelligenceEngine
from src.triage_ml.analytics.risk_detector import detect_backlog_risks
from src.triage_ml.analytics.schema import (
    BacklogRisk,
    RepositoryHealthScore,
    RepositoryIntelligenceReport,
    SimilarIssuePair
)
from src.triage_ml.analytics.similarity import discover_similar_issues
from src.triage_ml.data.github_client import GitHubClient, normalize_github_issue_for_triage, parse_github_repo_url
from src.triage_ml.prioritization.triage_engine import TriageEngine
from src.triage_ml.utils.logger import get_logger

logger = get_logger("routes_analytics")

router = APIRouter(prefix="/api/v1/analytics", tags=["Repository Intelligence"])


def _resolve_issues_payload(
    request: AnalyticsReportRequest,
    client: GitHubClient,
    engine: TriageEngine
) -> List[Dict[str, Any]]:
    """Resolves submitted issues or fetches and triages live from GitHub if repo_url provided."""
    if request.issues:
        return request.issues

    if request.repo_url:
        parsed = parse_github_repo_url(request.repo_url)
        raw_issues = client.fetch_issues(
            owner=parsed["owner"],
            repo=parsed["repo"],
            state="open",
            max_issues=30
        )
        triaged_items = []
        for raw in raw_issues:
            norm = normalize_github_issue_for_triage(raw)
            res = engine.analyze_issue(
                title=norm["title"],
                body=norm["body"],
                issue_id=norm["issue_id"],
                metadata=norm["metadata"]
            )
            triaged_items.append({
                "github_issue": raw,
                "triage_result": res.model_dump()
            })
        return triaged_items

    return []


@router.post(
    "/report",
    response_model=RepositoryIntelligenceReport,
    summary="Generate Comprehensive Repository Intelligence Report",
    description="Calculates health score, trends, bottlenecks, duplicates, recommendations, and AI executive summary."
)
def generate_analytics_report(
    request: AnalyticsReportRequest,
    intelligence: RepositoryIntelligenceEngine = Depends(get_intelligence_engine),
    client: GitHubClient = Depends(get_github_client),
    engine: TriageEngine = Depends(get_triage_engine)
) -> RepositoryIntelligenceReport:
    """Generates an end-to-end repository intelligence report."""
    try:
        items = _resolve_issues_payload(request, client, engine)
        repo_name = request.repository
        if request.repo_url and repo_name == "Repository Backlog":
            parsed = parse_github_repo_url(request.repo_url)
            repo_name = parsed["full_name"]

        report = intelligence.analyze_repository(items=items, repository_name=repo_name)
        return report
    except Exception as e:
        logger.error(f"Error compiling intelligence report: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate repository intelligence report due to an internal error."
        )


@router.post(
    "/health-score",
    response_model=RepositoryHealthScore,
    summary="Compute Repository Health Score",
    description="Calculates explainable 0 to 100 health score with granular factor deductions."
)
def compute_health_score(request: AnalyticsReportRequest) -> RepositoryHealthScore:
    """Computes transparent repository health score for submitted issue set."""
    return calculate_repository_health_score(request.issues)


@router.post(
    "/risks",
    response_model=List[BacklogRisk],
    summary="Detect Backlog Risks and Bottlenecks",
    description="Detects critical unresolved blockers, high-priority accumulations, and discussion deadlocks."
)
def detect_risks(request: AnalyticsReportRequest) -> List[BacklogRisk]:
    """Identifies operational risks and backlog accumulation bottlenecks."""
    return detect_backlog_risks(request.issues)


@router.post(
    "/similar",
    response_model=List[SimilarIssuePair],
    summary="Discover Potentially Related & Duplicate Issues",
    description="Discovers related issues and potential duplicate reports using TF-IDF cosine similarity."
)
def discover_duplicates(request: AnalyticsReportRequest) -> List[SimilarIssuePair]:
    """Computes pairwise issue similarity across submitted issues."""
    return discover_similar_issues(request.issues)


@router.post(
    "/export",
    response_model=ExportResponse,
    summary="Export Repository Issue Analytics",
    description="Exports filtered or triaged issues in structured CSV or JSON format."
)
def export_analytics_data(request: ExportRequest) -> ExportResponse:
    """Exports issues and triage metrics into CSV or JSON string format."""
    format_type = request.format.lower().strip()
    safe_repo = (request.repository or "repository").replace("/", "_").replace(" ", "_")

    if format_type == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "Issue_ID",
            "Title",
            "Category",
            "Confidence",
            "Priority_Level",
            "Priority_Score",
            "Severity",
            "Urgency",
            "State",
            "Author",
            "Comments_Count",
            "Labels",
            "Created_At"
        ])

        for item in request.issues:
            if "github_issue" in item and "triage_result" in item:
                gh = item.get("github_issue") or {}
                tr = item.get("triage_result") or {}
            else:
                tr = item
                gh = item.get("metadata", {}) or item

            issue_id = gh.get("number") or gh.get("id") or tr.get("issue_id", "")
            title = gh.get("title") or tr.get("title", "")
            cat = tr.get("predicted_category", "")
            conf = f"{float(tr.get('confidence', 0.0)) * 100:.1f}%"
            p_lvl = tr.get("priority", {}).get("level", "")
            p_score = tr.get("priority", {}).get("score", 0)
            sev = tr.get("severity", {}).get("level", "")
            urg = tr.get("urgency", {}).get("level", "")
            state = gh.get("state", "open")
            author = gh.get("author", "unknown")
            cmts = gh.get("comments_count", gh.get("comments", 0)) or 0
            raw_lbls = gh.get("labels", [])
            lbl_str = ";".join([l if isinstance(l, str) else l.get("name", "") for l in raw_lbls])
            created = gh.get("created_at", "")

            writer.writerow([
                issue_id, title, cat, conf, p_lvl, p_score, sev, urg, state, author, cmts, lbl_str, created
            ])

        content = output.getvalue()
        filename = f"{safe_repo}_triage_analytics.csv"

    else:
        # Default JSON export
        content = json.dumps(request.issues, indent=2, default=str)
        filename = f"{safe_repo}_triage_analytics.json"

    return ExportResponse(
        format=format_type,
        filename=filename,
        total_records=len(request.issues),
        content=content
    )
