"""
Phase 8: Advanced Analytics, Repository Intelligence & AI Insights Unit Tests.
Verifies metrics aggregation, time-series trends, health scoring, bottleneck risk detection,
duplicate discovery, executive summaries, export formatting, and FastAPI endpoints.
"""
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.client import TriageAPIClient
from src.triage_ml.analytics.health_score import calculate_repository_health_score
from src.triage_ml.analytics.metrics import calculate_issue_metrics
from src.triage_ml.analytics.repository_intelligence import RepositoryIntelligenceEngine
from src.triage_ml.analytics.risk_detector import detect_backlog_risks
from src.triage_ml.analytics.schema import (
    IssueMetrics,
    RepositoryHealthScore,
    RepositoryIntelligenceReport
)
from src.triage_ml.analytics.similarity import discover_similar_issues
from src.triage_ml.analytics.summary_generator import (
    generate_executive_summary,
    generate_repository_recommendations
)
from src.triage_ml.analytics.trends import calculate_trend_analysis


class TestPhase8AnalyticsIntelligence(unittest.TestCase):
    """Complete test suite for Phase 8 Repository Intelligence and Analytics."""

    def setUp(self):
        self.api_client = TestClient(app)
        self.now = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)

        # Standard sample fixture
        self.fixture_issues = [
            {
                "github_issue": {
                    "id": 101,
                    "number": 1,
                    "title": "Fatal SIGSEGV crash in worker thread pool",
                    "body": "Process aborts with core dump when receiving terminate signal.",
                    "state": "open",
                    "labels": ["bug", "critical"],
                    "author": "alice",
                    "comments_count": 9,
                    "created_at": "2026-11-01T10:00:00Z"
                },
                "triage_result": {
                    "issue_id": 1,
                    "predicted_category": "Bug",
                    "confidence": 0.92,
                    "priority": {"level": "P0", "score": 95},
                    "severity": {"level": "Critical"},
                    "urgency": {"level": "Immediate"}
                }
            },
            {
                "github_issue": {
                    "id": 102,
                    "number": 2,
                    "title": "Segmentation fault in worker process on shutdown",
                    "body": "Process aborts with fatal core dump when worker pool terminates.",
                    "state": "open",
                    "labels": ["bug"],
                    "author": "bob",
                    "comments_count": 2,
                    "created_at": "2026-11-08T10:00:00Z"
                },
                "triage_result": {
                    "issue_id": 2,
                    "predicted_category": "Bug",
                    "confidence": 0.88,
                    "priority": {"level": "P0", "score": 90},
                    "severity": {"level": "Critical"},
                    "urgency": {"level": "High"}
                }
            },
            {
                "github_issue": {
                    "id": 103,
                    "number": 3,
                    "title": "Add support for dark mode theme in dashboard",
                    "body": "Proposal to introduce dark midnight palette.",
                    "state": "closed",
                    "labels": ["enhancement"],
                    "author": "charlie",
                    "comments_count": 1,
                    "created_at": "2026-10-01T10:00:00Z",
                    "closed_at": "2026-10-15T10:00:00Z"
                },
                "triage_result": {
                    "issue_id": 3,
                    "predicted_category": "Feature",
                    "confidence": 0.85,
                    "priority": {"level": "P3", "score": 35},
                    "severity": {"level": "Low"},
                    "urgency": {"level": "Low"}
                }
            },
            {
                "github_issue": {
                    "id": 104,
                    "number": 4,
                    "title": "Update API documentation for v2 authentication",
                    "body": "",  # Empty description test
                    "state": "open",
                    "labels": [],  # Missing labels test
                    "author": "david",
                    "comments_count": 0,
                    "created_at": "2026-08-01T10:00:00Z"  # Stale issue test (>60 days)
                },
                "triage_result": {
                    "issue_id": 4,
                    "predicted_category": "Documentation",
                    "confidence": 0.79,
                    "priority": {"level": "P4", "score": 15},
                    "severity": {"level": "Low"},
                    "urgency": {"level": "Low"}
                }
            }
        ]

    # =========================================================================
    # 1. Core Metrics Calculation Tests
    # =========================================================================

    def test_calculate_issue_metrics_aggregation(self):
        """Verify metric totals, distributions, and averages across fixture."""
        m = calculate_issue_metrics(self.fixture_issues)
        self.assertEqual(m.total_issues, 4)
        self.assertEqual(m.open_issues, 3)
        self.assertEqual(m.closed_issues, 1)
        self.assertEqual(m.critical_issues, 2)
        self.assertEqual(m.category_distribution.get("Bug"), 2)
        self.assertEqual(m.category_distribution.get("Feature"), 1)
        self.assertEqual(m.category_distribution.get("Documentation"), 1)
        self.assertEqual(m.issues_without_description, 1)
        self.assertEqual(m.issues_without_labels, 1)
        self.assertAlmostEqual(m.avg_comments_per_issue, 3.0, places=1)
        self.assertGreater(m.avg_confidence, 0.70)

    def test_calculate_issue_metrics_empty_dataset(self):
        """Verify empty list returns zeroed IssueMetrics without crashing."""
        m = calculate_issue_metrics([])
        self.assertEqual(m.total_issues, 0)
        self.assertEqual(m.open_issues, 0)
        self.assertEqual(m.avg_comments_per_issue, 0.0)

    # =========================================================================
    # 2. Time-Series Trend Analysis Tests
    # =========================================================================

    def test_calculate_trend_analysis_weekly(self):
        """Verify weekly time-series bucketing, net delta, and backlog status."""
        trends = calculate_trend_analysis(self.fixture_issues, granularity="weekly")
        self.assertTrue(trends.has_historical_data)
        self.assertGreater(len(trends.time_points), 1)
        self.assertIn(trends.backlog_status, ["Growing", "Shrinking", "Stable"])

    def test_calculate_trend_analysis_insufficient_data(self):
        """Verify missing or single timestamp gracefully reports Insufficient Data."""
        single_item = [self.fixture_issues[0]]
        trends = calculate_trend_analysis(single_item)
        self.assertFalse(trends.has_historical_data)
        self.assertEqual(trends.backlog_status, "Insufficient Data")

    # =========================================================================
    # 3. Repository Health Score Tests
    # =========================================================================

    def test_health_score_with_critical_issues_deduction(self):
        """Verify critical blockers trigger deductions and appropriate classification."""
        health = calculate_repository_health_score(self.fixture_issues, now_dt=self.now)
        # Score starts at 100, deducted for 2 P0s (-24), stale issue (-3), empty desc (-10)
        self.assertLess(health.score, 80)
        self.assertIn(health.classification, ["Moderate Risk", "Needs Attention", "Critical"])
        self.assertTrue(health.is_confident)
        # Verify contributing factors exist
        factor_names = [f.name for f in health.factors]
        self.assertIn("Critical Blockers (P0)", factor_names)

    def test_health_score_healthy_repository(self):
        """Verify repository with zero critical items achieves high Healthy score."""
        clean_issues = [
            {
                "github_issue": {"title": "Docs typo", "body": "Fixed typo", "state": "closed", "labels": ["docs"]},
                "triage_result": {"predicted_category": "Documentation", "priority": {"level": "P4"}}
            },
            {
                "github_issue": {"title": "Add button", "body": "Button proposal", "state": "closed", "labels": ["feature"]},
                "triage_result": {"predicted_category": "Feature", "priority": {"level": "P3"}}
            },
            {
                "github_issue": {"title": "Small question", "body": "How to run?", "state": "closed", "labels": ["question"]},
                "triage_result": {"predicted_category": "Question", "priority": {"level": "P3"}}
            }
        ]
        health = calculate_repository_health_score(clean_issues, now_dt=self.now)
        self.assertGreaterEqual(health.score, 80)
        self.assertEqual(health.classification, "Healthy")

    def test_health_score_clamping_and_insufficient_sample(self):
        """Verify score is bounded in [0, 100] and flags limited sample sizes."""
        few_items = [self.fixture_issues[0]]
        health = calculate_repository_health_score(few_items)
        self.assertGreaterEqual(health.score, 0)
        self.assertLessEqual(health.score, 100)
        self.assertFalse(health.is_confident)
        self.assertIn("Insufficient sample size", health.confidence_reason)

    # =========================================================================
    # 4. Backlog Risk & Bottleneck Detection Tests
    # =========================================================================

    def test_detect_backlog_risks_finds_all_expected_bottlenecks(self):
        """Verify detector surfaces P0 blockers, stale issues, and discussion deadlocks."""
        risks = detect_backlog_risks(self.fixture_issues, now_dt=self.now)
        risk_types = [r.risk_type for r in risks]
        self.assertIn("Critical Blocker Backlog", risk_types)
        self.assertIn("Discussion Deadlock / High Churn", risk_types)
        self.assertIn("Stale Unresolved Issues", risk_types)

        # Verify P0 risk details
        p0_risk = next(r for r in risks if r.risk_id == "RISK-01-CRITICAL-BLOCKER")
        self.assertEqual(p0_risk.severity, "Critical")
        self.assertEqual(p0_risk.affected_count, 2)
        self.assertIn(1, p0_risk.affected_issue_ids)
        self.assertIn(2, p0_risk.affected_issue_ids)

    def test_detect_backlog_risks_empty_list(self):
        """Verify empty issue list returns empty risk list without errors."""
        risks = detect_backlog_risks([])
        self.assertEqual(risks, [])

    # =========================================================================
    # 5. Issue Similarity & Potential Duplicate Discovery Tests
    # =========================================================================

    def test_discover_similar_issues_detects_duplicate_pair(self):
        """Verify issues #1 and #2 with identical crash semantics are flagged as potential duplicates."""
        pairs = discover_similar_issues(self.fixture_issues, similarity_threshold=0.30)
        self.assertTrue(len(pairs) > 0)
        first_pair = pairs[0]
        # Should match #1 and #2
        matched_ids = {first_pair.issue_a_id, first_pair.issue_b_id}
        self.assertIn(1, matched_ids)
        self.assertIn(2, matched_ids)
        self.assertGreaterEqual(first_pair.similarity_score, 0.30)
        self.assertIn(first_pair.match_type, ["Potential Duplicate", "Related Issue"])
        self.assertTrue(len(first_pair.shared_terms) > 0)

    def test_discover_similar_issues_prevents_self_comparison(self):
        """Verify no issue is compared against itself."""
        pairs = discover_similar_issues(self.fixture_issues, similarity_threshold=0.10)
        for p in pairs:
            self.assertNotEqual(p.issue_a_id, p.issue_b_id)

    # =========================================================================
    # 6. Executive Summary & Recommendations Tests
    # =========================================================================

    def test_generate_repository_recommendations_and_summary(self):
        """Verify recommendations and narrative are grounded in actual metrics."""
        m = calculate_issue_metrics(self.fixture_issues)
        h = calculate_repository_health_score(self.fixture_issues, now_dt=self.now)
        r = detect_backlog_risks(self.fixture_issues, now_dt=self.now)
        t = calculate_trend_analysis(self.fixture_issues)
        sim = discover_similar_issues(self.fixture_issues)

        recs = generate_repository_recommendations(m, r, sim)
        self.assertTrue(len(recs) > 0)
        # First recommendation must address the P0 blockers
        self.assertEqual(recs[0].priority, "P0")
        self.assertIn("Critical", recs[0].title)

        summary = generate_executive_summary("pallets/flask", m, h, r, t, recs)
        self.assertIn("pallets/flask", summary.narrative)
        self.assertIn(h.classification, summary.narrative)
        self.assertTrue(len(summary.dominant_categories) > 0)

    # =========================================================================
    # 7. FastAPI REST Analytics Endpoints Tests
    # =========================================================================

    def test_api_analytics_report_endpoint(self):
        """Verify POST /api/v1/analytics/report compiles full RepositoryIntelligenceReport."""
        payload = {
            "repository": "pallets/flask",
            "issues": self.fixture_issues
        }
        res = self.api_client.post("/api/v1/analytics/report", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["repository"], "pallets/flask")
        self.assertIn("health_score", data)
        self.assertIn("metrics", data)
        self.assertIn("risks", data)
        self.assertIn("similar_issues", data)
        self.assertIn("summary", data)

    def test_api_health_score_endpoint(self):
        """Verify POST /api/v1/analytics/health-score returns calculated score."""
        payload = {"issues": self.fixture_issues}
        res = self.api_client.post("/api/v1/analytics/health-score", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("score", data)
        self.assertIn("classification", data)

    def test_api_export_csv_and_json(self):
        """Verify POST /api/v1/analytics/export returns CSV and JSON formatted strings."""
        # Test CSV export
        csv_req = {
            "format": "csv",
            "repository": "test/repo",
            "issues": self.fixture_issues
        }
        res_csv = self.api_client.post("/api/v1/analytics/export", json=csv_req)
        self.assertEqual(res_csv.status_code, 200)
        csv_data = res_csv.json()
        self.assertEqual(csv_data["format"], "csv")
        self.assertIn("Issue_ID,Title,Category", csv_data["content"])

        # Test JSON export
        json_req = {
            "format": "json",
            "repository": "test/repo",
            "issues": self.fixture_issues
        }
        res_json = self.api_client.post("/api/v1/analytics/export", json=json_req)
        self.assertEqual(res_json.status_code, 200)
        json_data = res_json.json()
        self.assertEqual(json_data["format"], "json")
        self.assertEqual(json_data["total_records"], 4)

    # =========================================================================
    # 8. Dashboard TriageAPIClient Analytics Methods Tests
    # =========================================================================

    @patch("requests.Session.post")
    def test_dashboard_client_analytics_methods(self, mock_post):
        """Verify TriageAPIClient calls /analytics/report and /analytics/export."""
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "repository": "mock/repo",
            "health_score": {"score": 85, "classification": "Healthy"},
            "metrics": {"total_issues": 10}
        }
        mock_post.return_value = mock_res

        client = TriageAPIClient(base_url="http://mock:8000")
        report = client.get_analytics_report(issues=self.fixture_issues, repository="mock/repo")
        self.assertEqual(report["repository"], "mock/repo")
        self.assertEqual(report["health_score"]["score"], 85)


if __name__ == "__main__":
    unittest.main()
