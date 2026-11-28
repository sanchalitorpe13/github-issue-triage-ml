"""
GitHub REST API Integration Endpoints.
Provides repository validation, metadata extraction, issue fetching,
and automated ML-powered repository triage analysis.
"""
from typing import Dict, List
from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_github_client, get_triage_engine
from app.schemas import (
    GitHubFetchIssuesRequest,
    GitHubFetchIssuesResponse,
    GitHubIssueItem,
    GitHubRepoInfoResponse,
    GitHubRepoTriageItem,
    GitHubRepoTriageResponse,
    GitHubRepoValidateRequest
)
from src.triage_ml.data.github_client import (
    GitHubAuthError,
    GitHubClient,
    GitHubClientError,
    GitHubInvalidURLError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    normalize_github_issue_for_triage,
    parse_github_repo_url
)
from src.triage_ml.prioritization.triage_engine import TriageEngine
from src.triage_ml.utils.logger import get_logger

logger = get_logger("routes_github")

router = APIRouter(prefix="/api/v1/github", tags=["GitHub Integration"])


@router.post(
    "/validate",
    response_model=GitHubRepoInfoResponse,
    summary="Validate GitHub Repository URL",
    description="Validates a GitHub repository URL or 'owner/repo' identifier and retrieves repository metadata."
)
def validate_repository(
    request: GitHubRepoValidateRequest,
    client: GitHubClient = Depends(get_github_client)
) -> GitHubRepoInfoResponse:
    """Validates repository URL format and verifies existence via GitHub REST API."""
    try:
        parsed = parse_github_repo_url(request.repo_url)
        repo_data = client.get_repository(owner=parsed["owner"], repo=parsed["repo"])
        return GitHubRepoInfoResponse(**repo_data)

    except GitHubInvalidURLError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except GitHubNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except GitHubRateLimitError as e:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(e))
    except GitHubAuthError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except GitHubClientError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error validating repo '{request.repo_url}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred during repository validation."
        )


@router.post(
    "/repository",
    response_model=GitHubRepoInfoResponse,
    summary="Get GitHub Repository Details",
    description="Retrieves complete repository information including open issues count, stars, and language."
)
def get_repository_details(
    request: GitHubRepoValidateRequest,
    client: GitHubClient = Depends(get_github_client)
) -> GitHubRepoInfoResponse:
    """Retrieves full repository metadata from GitHub."""
    return validate_repository(request=request, client=client)


@router.post(
    "/issues",
    response_model=GitHubFetchIssuesResponse,
    summary="Fetch Issues from GitHub Repository",
    description="Fetches real issues from a GitHub repository with pull request exclusion, pagination, and state filtering."
)
def fetch_repository_issues(
    request: GitHubFetchIssuesRequest,
    client: GitHubClient = Depends(get_github_client)
) -> GitHubFetchIssuesResponse:
    """Fetches and normalizes authentic issues from the specified repository."""
    try:
        parsed = parse_github_repo_url(request.repo_url)
        raw_issues = client.fetch_issues(
            owner=parsed["owner"],
            repo=parsed["repo"],
            state=request.state or "open",
            max_issues=request.max_issues or 30,
            labels=request.labels,
            since=request.since
        )

        issue_items = [GitHubIssueItem(**issue) for issue in raw_issues]
        return GitHubFetchIssuesResponse(
            repository=parsed["full_name"],
            total_fetched=len(issue_items),
            issues=issue_items
        )

    except GitHubInvalidURLError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except GitHubNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except GitHubRateLimitError as e:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(e))
    except GitHubAuthError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except GitHubClientError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error fetching issues for '{request.repo_url}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while fetching issues."
        )


@router.post(
    "/triage",
    response_model=GitHubRepoTriageResponse,
    summary="Fetch and Triage GitHub Repository Issues",
    description="Fetches real issues from a repository and runs the intelligent ML triage engine on all fetched issues."
)
def triage_repository_issues(
    request: GitHubFetchIssuesRequest,
    client: GitHubClient = Depends(get_github_client),
    engine: TriageEngine = Depends(get_triage_engine)
) -> GitHubRepoTriageResponse:
    """Fetches repository issues and performs complete ML triage classification and prioritization."""
    try:
        parsed = parse_github_repo_url(request.repo_url)
        raw_issues = client.fetch_issues(
            owner=parsed["owner"],
            repo=parsed["repo"],
            state=request.state or "open",
            max_issues=request.max_issues or 30,
            labels=request.labels,
            since=request.since
        )

        triage_items: List[GitHubRepoTriageItem] = []
        cat_dist: Dict[str, int] = {"Bug": 0, "Feature": 0, "Documentation": 0, "Question": 0}
        priority_dist: Dict[str, int] = {"P0": 0, "P1": 0, "P2": 0, "P3": 0, "P4": 0}
        severity_dist: Dict[str, int] = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        urgency_dist: Dict[str, int] = {"Immediate": 0, "High": 0, "Medium": 0, "Low": 0}
        total_conf = 0.0

        for raw_issue in raw_issues:
            # 1. Normalize for ML triage
            norm = normalize_github_issue_for_triage(raw_issue)

            # 2. Execute Triage Engine
            triage_res = engine.analyze_issue(
                title=norm["title"],
                body=norm["body"],
                issue_id=norm["issue_id"],
                metadata=norm["metadata"]
            )

            # 3. Update aggregations
            cat = triage_res.predicted_category
            if cat in cat_dist:
                cat_dist[cat] += 1
            else:
                cat_dist[cat] = 1

            p_lvl = triage_res.priority.level
            if p_lvl in priority_dist:
                priority_dist[p_lvl] += 1

            sev_lvl = triage_res.severity.level
            if sev_lvl in severity_dist:
                severity_dist[sev_lvl] += 1

            urg_lvl = triage_res.urgency.level
            if urg_lvl in urgency_dist:
                urgency_dist[urg_lvl] += 1

            total_conf += triage_res.confidence

            # Pair GitHub issue item and triage result
            issue_item = GitHubIssueItem(**raw_issue)
            triage_items.append(GitHubRepoTriageItem(
                github_issue=issue_item,
                triage_result=triage_res
            ))

        total_triaged = len(triage_items)
        avg_conf = round(total_conf / total_triaged, 4) if total_triaged > 0 else 0.0
        high_priority = priority_dist.get("P0", 0) + priority_dist.get("P1", 0)
        critical = priority_dist.get("P0", 0)

        return GitHubRepoTriageResponse(
            repository=parsed["full_name"],
            repo_url=parsed["html_url"],
            total_fetched=len(raw_issues),
            total_triaged=total_triaged,
            category_distribution=cat_dist,
            priority_distribution=priority_dist,
            severity_distribution=severity_dist,
            urgency_distribution=urgency_dist,
            average_confidence=avg_conf,
            high_priority_count=high_priority,
            critical_count=critical,
            items=triage_items
        )

    except GitHubInvalidURLError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except GitHubNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except GitHubRateLimitError as e:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(e))
    except GitHubAuthError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except GitHubClientError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error during repo triage for '{request.repo_url}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred during repository triage."
        )
