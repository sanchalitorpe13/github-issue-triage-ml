"""
Repository Analytics, Intelligence & AI Insights Package.
"""
from src.triage_ml.analytics.schema import (
    IssueMetrics,
    TimeTrendPoint,
    TrendAnalysis,
    HealthFactor,
    RepositoryHealthScore,
    BacklogRisk,
    SimilarIssuePair,
    RepositoryRecommendation,
    RepositoryExecutiveSummary,
    RepositoryIntelligenceReport
)
from src.triage_ml.analytics.metrics import calculate_issue_metrics
from src.triage_ml.analytics.trends import calculate_trend_analysis
from src.triage_ml.analytics.health_score import calculate_repository_health_score
from src.triage_ml.analytics.risk_detector import detect_backlog_risks
from src.triage_ml.analytics.similarity import discover_similar_issues
from src.triage_ml.analytics.summary_generator import (
    generate_repository_recommendations,
    generate_executive_summary
)
from src.triage_ml.analytics.repository_intelligence import RepositoryIntelligenceEngine

__all__ = [
    "IssueMetrics",
    "TimeTrendPoint",
    "TrendAnalysis",
    "HealthFactor",
    "RepositoryHealthScore",
    "BacklogRisk",
    "SimilarIssuePair",
    "RepositoryRecommendation",
    "RepositoryExecutiveSummary",
    "RepositoryIntelligenceReport",
    "calculate_issue_metrics",
    "calculate_trend_analysis",
    "calculate_repository_health_score",
    "detect_backlog_risks",
    "discover_similar_issues",
    "generate_repository_recommendations",
    "generate_executive_summary",
    "RepositoryIntelligenceEngine"
]
