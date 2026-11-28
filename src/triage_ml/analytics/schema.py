"""
Phase 8: Repository Analytics & Intelligence Schemas.
Pydantic contracts for aggregated metrics, trend analyses, repository health scoring,
backlog bottleneck detection, issue similarity, and executive summaries.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class IssueMetrics(BaseModel):
    """Core aggregated metrics across analyzed issues."""
    total_issues: int = 0
    open_issues: int = 0
    closed_issues: int = 0
    unresolved_issues: int = 0
    high_priority_issues: int = 0      # P0 + P1
    critical_issues: int = 0           # P0
    high_severity_issues: int = 0      # Critical + High
    urgent_issues: int = 0             # Immediate + High
    category_distribution: Dict[str, int] = Field(default_factory=dict)
    priority_distribution: Dict[str, int] = Field(default_factory=dict)
    severity_distribution: Dict[str, int] = Field(default_factory=dict)
    urgency_distribution: Dict[str, int] = Field(default_factory=dict)
    state_distribution: Dict[str, int] = Field(default_factory=dict)
    labels_distribution: Dict[str, int] = Field(default_factory=dict)
    avg_comments_per_issue: float = 0.0
    issues_without_description: int = 0
    issues_without_labels: int = 0
    avg_confidence: float = 0.0


class TimeTrendPoint(BaseModel):
    """Metrics snapshot for an individual time window."""
    period: str
    created_count: int = 0
    closed_count: int = 0
    net_backlog_delta: int = 0
    cumulative_open: int = 0
    p0_count: int = 0
    p1_count: int = 0


class TrendAnalysis(BaseModel):
    """Historical time-series trend analysis across issue lifecycle."""
    has_historical_data: bool = False
    granularity: str = "weekly"
    time_points: List[TimeTrendPoint] = Field(default_factory=list)
    backlog_growth_rate: float = 0.0
    backlog_status: str = "Insufficient Data"
    summary: str = ""


class HealthFactor(BaseModel):
    """Individual contributing factor to the Repository Health Score."""
    name: str
    score_impact: int
    status: str                         # "Good", "Warning", "Critical"
    description: str
    metric_value: str


class RepositoryHealthScore(BaseModel):
    """Measurable 0-100 score evaluating repository maintenance health."""
    score: int = Field(ge=0, le=100)
    classification: str                 # "Healthy", "Moderate Risk", "Needs Attention", "Critical"
    is_confident: bool = True
    confidence_reason: str = ""
    factors: List[HealthFactor] = Field(default_factory=list)
    summary: str = ""


class BacklogRisk(BaseModel):
    """Identified bottleneck or operational risk in issue backlog."""
    risk_id: str
    risk_type: str
    severity: str                       # "Critical", "High", "Medium", "Low"
    affected_count: int
    affected_issue_ids: List[Union[int, str]] = Field(default_factory=list)
    explanation: str
    supporting_data: Dict[str, Any] = Field(default_factory=dict)
    suggested_action: str


class SimilarIssuePair(BaseModel):
    """Pair of issues with high textual similarity indicating potential duplicate."""
    issue_a_id: Union[int, str]
    issue_a_title: str
    issue_b_id: Union[int, str]
    issue_b_title: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    match_type: str                     # "Potential Duplicate" (>=0.82) or "Related Issue"
    shared_terms: List[str] = Field(default_factory=list)


class RepositoryRecommendation(BaseModel):
    """Repository-level strategic recommendation grounded in data."""
    title: str
    priority: str                       # "P0", "P1", "P2", "P3"
    reason: str
    evidence: str
    recommended_action: str
    related_issues: List[Union[int, str]] = Field(default_factory=list)


class RepositoryExecutiveSummary(BaseModel):
    """Synthesized AI executive briefing of repository status."""
    overall_health: str
    dominant_categories: List[str] = Field(default_factory=list)
    critical_concerns: List[str] = Field(default_factory=list)
    backlog_status: str
    emerging_patterns: List[str] = Field(default_factory=list)
    positive_indicators: List[str] = Field(default_factory=list)
    key_actions: List[str] = Field(default_factory=list)
    narrative: str


class RepositoryIntelligenceReport(BaseModel):
    """Comprehensive intelligence package combining all analytics for a repository."""
    repository: str
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    metrics: IssueMetrics
    trends: TrendAnalysis
    health_score: RepositoryHealthScore
    risks: List[BacklogRisk] = Field(default_factory=list)
    similar_issues: List[SimilarIssuePair] = Field(default_factory=list)
    recommendations: List[RepositoryRecommendation] = Field(default_factory=list)
    summary: RepositoryExecutiveSummary
