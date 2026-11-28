"""
Unified Repository Intelligence Coordinator.
Orchestrates metrics, trends, health scoring, risk detection,
duplicate discovery, and AI executive summaries into a consolidated intelligence package.
"""
from typing import Any, Dict, List, Optional
from src.triage_ml.analytics.health_score import calculate_repository_health_score
from src.triage_ml.analytics.metrics import calculate_issue_metrics
from src.triage_ml.analytics.risk_detector import detect_backlog_risks
from src.triage_ml.analytics.schema import RepositoryIntelligenceReport
from src.triage_ml.analytics.similarity import discover_similar_issues
from src.triage_ml.analytics.summary_generator import (
    generate_executive_summary,
    generate_repository_recommendations
)
from src.triage_ml.analytics.trends import calculate_trend_analysis
from src.triage_ml.utils.logger import get_logger

logger = get_logger("repository_intelligence")


class RepositoryIntelligenceEngine:
    """Production service coordinating all Phase 8 repository intelligence capabilities."""

    def analyze_repository(
        self,
        items: List[Dict[str, Any]],
        repository_name: Optional[str] = None
    ) -> RepositoryIntelligenceReport:
        """
        Executes end-to-end repository intelligence analysis on issue collection.

        Args:
            items: List of issues or paired GitHubRepoTriageItem objects.
            repository_name: Optional display name for repository.

        Returns:
            RepositoryIntelligenceReport: Structured, comprehensive intelligence package.
        """
        repo_name = repository_name or "Repository Backlog"
        logger.info(f"Generating repository intelligence report for '{repo_name}' across {len(items)} issues...")

        # 1. Calculate Core Issue Metrics
        metrics = calculate_issue_metrics(items)

        # 2. Compute Historical Time-Series Trends
        trends = calculate_trend_analysis(items)

        # 3. Compute Repository Health Score & Deductions
        health = calculate_repository_health_score(items)

        # 4. Detect Backlog Risks & Operational Bottlenecks
        risks = detect_backlog_risks(items)

        # 5. Discover Potentially Related Issues and Duplicates
        similar_issues = discover_similar_issues(items)

        # 6. Generate Actionable Maintainer Recommendations
        recommendations = generate_repository_recommendations(metrics, risks, similar_issues)

        # 7. Synthesize Executive Narrative Summary
        summary = generate_executive_summary(
            repository_name=repo_name,
            metrics=metrics,
            health=health,
            risks=risks,
            trends=trends,
            recs=recommendations
        )

        return RepositoryIntelligenceReport(
            repository=repo_name,
            metrics=metrics,
            trends=trends,
            health_score=health,
            risks=risks,
            similar_issues=similar_issues,
            recommendations=recommendations,
            summary=summary
        )
