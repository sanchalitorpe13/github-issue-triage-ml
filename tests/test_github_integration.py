"""
Phase 7: GitHub REST API Integration & Triage Unit Tests.
Tests URL parsing, validation, SSRF rejection, client error mapping, pull request
filtering, normalization, FastAPI endpoints, ML pipeline integration, and API client.
Uses mocked HTTP requests for 100% deterministic, offline execution.
"""
import unittest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.client import TriageAPIClient, APIClientError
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


class TestPhase7GitHubIntegration(unittest.TestCase):
    """Complete test suite for Phase 7 GitHub REST API integration."""

    def setUp(self):
        self.api_client = TestClient(app)
        self.github_client = GitHubClient(token="mock_safe_token")
        self.triage_engine = TriageEngine()

    # =========================================================================
    # 1. URL Parsing & Security Validation Tests
    # =========================================================================

    def test_parse_valid_github_urls(self):
        """Verify parsing of various valid GitHub repository URL formats."""
        valid_cases = [
            ("https://github.com/pallets/flask", "pallets", "flask"),
            ("https://github.com/pallets/flask/", "pallets", "flask"),
            ("https://github.com/pallets/flask/issues", "pallets", "flask"),
            ("https://github.com/pallets/flask/issues/42", "pallets", "flask"),
            ("http://github.com/tiangolo/fastapi", "tiangolo", "fastapi"),
            ("github.com/psf/requests", "psf", "requests"),
            ("scikit-learn/scikit-learn", "scikit-learn", "scikit-learn"),
            ("https://github.com/torvalds/linux.git", "torvalds", "linux"),
            ("https://api.github.com/repos/pandas-dev/pandas", "pandas-dev", "pandas"),
        ]
        for url, expected_owner, expected_repo in valid_cases:
            with self.subTest(url=url):
                res = parse_github_repo_url(url)
                self.assertEqual(res["owner"], expected_owner)
                self.assertEqual(res["repo"], expected_repo)
                self.assertEqual(res["full_name"], f"{expected_owner}/{expected_repo}")
                self.assertEqual(res["html_url"], f"https://github.com/{expected_owner}/{expected_repo}")

    def test_parse_invalid_hosts_ssrf_protection(self):
        """Verify strict rejection of unauthorized hosts to prevent SSRF."""
        invalid_hosts = [
            "https://gitlab.com/owner/repo",
            "https://bitbucket.org/owner/repo",
            "https://attacker.com/pallets/flask",
            "http://127.0.0.1/pallets/flask",
            "http://localhost/pallets/flask",
            "ftp://github.com/pallets/flask",
        ]
        for url in invalid_hosts:
            with self.subTest(url=url):
                with self.assertRaises(GitHubInvalidURLError):
                    parse_github_repo_url(url)

    def test_parse_malformed_urls_and_inputs(self):
        """Verify rejection of malformed or empty repository inputs."""
        malformed_inputs = [
            "",
            "   ",
            None,
            123,
            "https://github.com/",
            "https://github.com/owner",
            "justoneword",
            "owner//repo",
            "invalid!owner/repo",
            "owner/invalid$repo",
        ]
        for val in malformed_inputs:
            with self.subTest(val=val):
                with self.assertRaises(GitHubInvalidURLError):
                    parse_github_repo_url(val)

    # =========================================================================
    # 2. GitHubClient Metadata & Error Handling Tests
    # =========================================================================

    @patch("requests.Session.get")
    def test_get_repository_success(self, mock_get):
        """Verify successful repository metadata retrieval."""
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "owner": {"login": "pallets"},
            "name": "flask",
            "full_name": "pallets/flask",
            "html_url": "https://github.com/pallets/flask",
            "description": "The Python micro framework for building web applications.",
            "open_issues_count": 45,
            "stargazers_count": 68000,
            "forks_count": 16000,
            "language": "Python",
            "private": False,
            "default_branch": "main",
            "topics": ["python", "flask", "web"]
        }
        mock_get.return_value = mock_res

        repo = self.github_client.get_repository("pallets", "flask")
        self.assertEqual(repo["full_name"], "pallets/flask")
        self.assertEqual(repo["open_issues_count"], 45)
        self.assertEqual(repo["stars_count"], 68000)
        self.assertFalse(repo["is_private"])

    @patch("requests.Session.get")
    def test_get_repository_not_found(self, mock_get):
        """Verify HTTP 404 raises GitHubNotFoundError."""
        mock_res = MagicMock()
        mock_res.status_code = 404
        mock_get.return_value = mock_res

        with self.assertRaises(GitHubNotFoundError):
            self.github_client.get_repository("nonexistent", "fake-repo")

    @patch("requests.Session.get")
    def test_get_repository_rate_limited(self, mock_get):
        """Verify HTTP 403 with 0 remaining calls raises GitHubRateLimitError."""
        mock_res = MagicMock()
        mock_res.status_code = 403
        mock_res.headers = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1730000000"}
        mock_get.return_value = mock_res

        with self.assertRaises(GitHubRateLimitError):
            self.github_client.get_repository("pallets", "flask")

    @patch("requests.Session.get")
    def test_get_rate_limit_status(self, mock_get):
        """Verify rate limit check parsing."""
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "resources": {
                "core": {"limit": 5000, "remaining": 4995, "reset": 1730001000}
            }
        }
        mock_get.return_value = mock_res

        limits = self.github_client.get_rate_limit()
        self.assertEqual(limits["limit"], 5000)
        self.assertEqual(limits["remaining"], 4995)

    # =========================================================================
    # 3. Issue Fetching & Normalization Tests
    # =========================================================================

    @patch("requests.Session.get")
    def test_fetch_issues_skips_pull_requests(self, mock_get):
        """Verify pull requests in GitHub API response are strictly excluded."""
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = [
            {
                "id": 101,
                "number": 1,
                "title": "Bug in parser",
                "body": "Null pointer on empty input",
                "state": "open",
                "labels": [{"name": "bug"}],
                "user": {"login": "alice"},
                "assignees": [],
                "comments": 2,
                "created_at": "2026-11-20T10:00:00Z"
            },
            {
                "id": 102,
                "number": 2,
                "title": "Fix parser bug PR",
                "body": "This PR fixes the null pointer",
                "pull_request": {"url": "https://api.github.com/repos/pallets/flask/pulls/2"},
                "state": "open",
                "labels": [],
                "user": {"login": "bob"}
            },
            {
                "id": 103,
                "number": 3,
                "title": "Add feature X",
                "body": "Proposal to add feature X",
                "state": "open",
                "labels": [{"name": "feature"}],
                "user": {"login": "charlie"},
                "comments": 0
            }
        ]
        mock_get.return_value = mock_res

        issues = self.github_client.fetch_issues("pallets", "flask", max_issues=10)
        self.assertEqual(len(issues), 2)
        self.assertEqual(issues[0]["number"], 1)
        self.assertEqual(issues[0]["title"], "Bug in parser")
        self.assertEqual(issues[1]["number"], 3)
        self.assertEqual(issues[1]["title"], "Add feature X")

    def test_normalize_issue_for_triage_handles_missing_fields(self):
        """Verify normalization gracefully handles None, missing body, and raw structures."""
        raw_issue = {
            "id": 2048,
            "number": 55,
            "repository": "pallets/flask",
            "title": None,  # Missing title
            "body": None,   # Missing body
            "labels": ["bug", "defect"],
            "author": "octocat",
            "state": "open",
            "html_url": "https://github.com/pallets/flask/issues/55"
        }
        normalized = normalize_github_issue_for_triage(raw_issue)
        self.assertEqual(normalized["title"], "[Untitled Issue #55]")
        self.assertEqual(normalized["body"], "")
        self.assertEqual(normalized["issue_id"], 55)
        self.assertEqual(normalized["metadata"]["author"], "octocat")
        self.assertEqual(normalized["metadata"]["existing_labels"], ["bug", "defect"])

    # =========================================================================
    # 4. ML Triage Integration with Normalized GitHub Issues
    # =========================================================================

    def test_triage_engine_analyzes_normalized_issue(self):
        """Verify real ML classification and priority scoring on normalized issue."""
        raw_issue = {
            "id": 501,
            "number": 102,
            "repository": "pallets/flask",
            "title": "Segmentation fault when handling invalid HTTP header character",
            "body": "Fatal crash occurs with core dump traceback in worker thread.\n\n```python\nTraceback:\nValueError\n```",
            "labels": ["bug"],
            "author": "developer",
            "state": "open",
            "html_url": "https://github.com/pallets/flask/issues/102"
        }
        norm = normalize_github_issue_for_triage(raw_issue)
        res = self.triage_engine.analyze_issue(
            title=norm["title"],
            body=norm["body"],
            issue_id=norm["issue_id"],
            metadata=norm["metadata"]
        )
        self.assertEqual(res.predicted_category, "Bug")
        self.assertIn(res.priority.level, ["P0", "P1"])
        self.assertGreater(res.confidence, 0.25)
        self.assertLessEqual(res.confidence, 1.0)
        self.assertTrue(len(res.recommendations) > 0)

    # =========================================================================
    # 5. FastAPI GitHub Router Endpoints Tests
    # =========================================================================

    @patch("src.triage_ml.data.github_client.GitHubClient.get_repository")
    def test_api_validate_repository_success(self, mock_get_repo):
        """Verify POST /api/v1/github/validate returns repository metadata."""
        mock_get_repo.return_value = {
            "owner": "pallets",
            "name": "flask",
            "full_name": "pallets/flask",
            "html_url": "https://github.com/pallets/flask",
            "description": "Flask web microframework",
            "open_issues_count": 50,
            "stars_count": 68000,
            "forks_count": 16000,
            "language": "Python",
            "is_private": False,
            "default_branch": "main",
            "topics": ["python", "flask"]
        }
        res = self.api_client.post("/api/v1/github/validate", json={"repo_url": "https://github.com/pallets/flask"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["full_name"], "pallets/flask")
        self.assertEqual(data["stars_count"], 68000)

    def test_api_validate_repository_invalid_url(self):
        """Verify POST /api/v1/github/validate returns 400 on malformed or external host URL."""
        res = self.api_client.post("/api/v1/github/validate", json={"repo_url": "https://attacker.com/repo"})
        self.assertEqual(res.status_code, 400)
        self.assertIn("Unsupported host", res.json()["message"])

    @patch("src.triage_ml.data.github_client.GitHubClient.fetch_issues")
    def test_api_fetch_issues_endpoint(self, mock_fetch):
        """Verify POST /api/v1/github/issues returns standardized issue list."""
        mock_fetch.return_value = [
            {
                "id": 1,
                "number": 10,
                "repository": "pallets/flask",
                "title": "Typo in tutorial docs",
                "body": "Line 42 has a spelling error.",
                "state": "open",
                "labels": ["documentation"],
                "author": "contributor",
                "assignees": [],
                "comments_count": 1,
                "milestone": None,
                "html_url": "https://github.com/pallets/flask/issues/10",
                "created_at": "2026-11-20T10:00:00Z"
            }
        ]
        res = self.api_client.post("/api/v1/github/issues", json={"repo_url": "pallets/flask", "max_issues": 5})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total_fetched"], 1)
        self.assertEqual(data["issues"][0]["number"], 10)

    @patch("src.triage_ml.data.github_client.GitHubClient.fetch_issues")
    def test_api_triage_repository_endpoint(self, mock_fetch):
        """Verify POST /api/v1/github/triage executes ML analysis across fetched issues."""
        mock_fetch.return_value = [
            {
                "id": 1,
                "number": 1,
                "repository": "pallets/flask",
                "title": "Fatal segmentation fault in response stream",
                "body": "Process aborts with exit code 139 on high throughput.",
                "state": "open",
                "labels": ["bug"],
                "author": "engineer",
                "assignees": [],
                "comments_count": 5,
                "milestone": None,
                "html_url": "https://github.com/pallets/flask/issues/1",
                "created_at": "2026-11-20T10:00:00Z"
            },
            {
                "id": 2,
                "number": 2,
                "repository": "pallets/flask",
                "title": "Update README with installation instructions",
                "body": "Add pip install instructions to quickstart section.",
                "state": "open",
                "labels": ["docs"],
                "author": "techwriter",
                "assignees": [],
                "comments_count": 0,
                "milestone": None,
                "html_url": "https://github.com/pallets/flask/issues/2",
                "created_at": "2026-11-21T10:00:00Z"
            }
        ]
        payload = {
            "repo_url": "https://github.com/pallets/flask",
            "state": "open",
            "max_issues": 10
        }
        res = self.api_client.post("/api/v1/github/triage", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["repository"], "pallets/flask")
        self.assertEqual(data["total_triaged"], 2)
        self.assertIn("category_distribution", data)
        self.assertIn("priority_distribution", data)
        self.assertEqual(len(data["items"]), 2)
        # Verify first item was classified as Bug
        first_triage = data["items"][0]["triage_result"]
        self.assertEqual(first_triage["predicted_category"], "Bug")

    # =========================================================================
    # 6. Dashboard TriageAPIClient GitHub Integration Tests
    # =========================================================================

    @patch("requests.Session.post")
    def test_dashboard_client_validate_repo(self, mock_post):
        """Verify TriageAPIClient.validate_github_repo dispatches and parses response."""
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "owner": "pallets",
            "name": "flask",
            "full_name": "pallets/flask",
            "html_url": "https://github.com/pallets/flask",
            "stars_count": 68000
        }
        mock_post.return_value = mock_res

        client = TriageAPIClient(base_url="http://mock:8000")
        info = client.validate_github_repo("pallets/flask")
        self.assertEqual(info["full_name"], "pallets/flask")
        self.assertEqual(info["stars_count"], 68000)

    @patch("requests.Session.post")
    def test_dashboard_client_triage_github_repo(self, mock_post):
        """Verify TriageAPIClient.triage_github_repo dispatches and parses response."""
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "repository": "pallets/flask",
            "repo_url": "https://github.com/pallets/flask",
            "total_fetched": 1,
            "total_triaged": 1,
            "category_distribution": {"Bug": 1},
            "priority_distribution": {"P0": 1},
            "severity_distribution": {"Critical": 1},
            "urgency_distribution": {"Immediate": 1},
            "average_confidence": 0.95,
            "high_priority_count": 1,
            "critical_count": 1,
            "items": []
        }
        mock_post.return_value = mock_res

        client = TriageAPIClient(base_url="http://mock:8000")
        res = client.triage_github_repo("pallets/flask", max_issues=5)
        self.assertEqual(res["repository"], "pallets/flask")
        self.assertEqual(res["total_triaged"], 1)
        self.assertEqual(res["critical_count"], 1)


if __name__ == "__main__":
    unittest.main()
