"""
API Client for GitHub Issue Triage REST Backend.
Centralizes all HTTP communication with the FastAPI backend service.
Provides timeouts, error handling, health checks, model info, and triage execution.
"""
import os
from typing import Any, Dict, List, Optional
import requests

from config.settings import settings
from src.triage_ml.utils.logger import get_logger

logger = get_logger("api_client")


class APIClientError(Exception):
    """Exception raised when API communication or server fails."""
    def __init__(self, message: str, status_code: Optional[int] = None, details: Any = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details


class TriageAPIClient:
    """Robust client interacting with the FastAPI backend."""

    def __init__(self, base_url: Optional[str] = None, timeout: int = 15):
        # Default to environment variable or standard local FastAPI port
        self.base_url = (base_url or os.getenv("TRIAGE_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "IssueIntelligence-Dashboard/2.0"
        })

    def check_health(self) -> Dict[str, Any]:
        """
        Queries detailed system health endpoint.

        Returns:
            Dict[str, Any]: Diagnostic health information.

        Raises:
            APIClientError: If connection fails or returns unhealthy.
        """
        url = f"{self.base_url}/api/v1/health"
        try:
            res = self.session.get(url, timeout=self.timeout)
            if res.status_code == 200:
                return res.json()
            # Try basic health fallback
            fallback_res = self.session.get(f"{self.base_url}/health", timeout=self.timeout)
            if fallback_res.status_code == 200:
                return {"status": "healthy", "model_loaded": True, "triage_engine_status": "operational"}
            raise APIClientError(f"Health check failed with HTTP {res.status_code}", status_code=res.status_code)
        except requests.exceptions.ConnectionError:
            raise APIClientError(
                f"Cannot connect to FastAPI backend at {self.base_url}. Ensure the server is running.",
                status_code=503
            )
        except requests.exceptions.Timeout:
            raise APIClientError(f"Connection to backend at {self.base_url} timed out.", status_code=504)
        except Exception as e:
            raise APIClientError(f"Unexpected health check error: {str(e)}")

    def get_model_info(self) -> Dict[str, Any]:
        """
        Queries active ML model metadata and evaluation summary.

        Returns:
            Dict[str, Any]: Sanitized model information.
        """
        url = f"{self.base_url}/api/v1/model/info"
        try:
            res = self.session.get(url, timeout=self.timeout)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if res.headers.get("content-type") == "application/json" else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(f"Failed to fetch model info: {msg}", status_code=res.status_code)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Cannot connect to FastAPI backend at {self.base_url}.", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Error querying model info: {str(e)}")

    def triage_issue(
        self,
        title: str,
        body: Optional[str] = "",
        repository: Optional[str] = None,
        issue_number: Optional[int] = None,
        labels: Optional[List[str]] = None,
        state: Optional[str] = "open",
        url: Optional[str] = None,
        author: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Submits a single issue for ML classification and priority triage.

        Returns:
            Dict[str, Any]: Complete validated TriageResult.
        """
        endpoint = f"{self.base_url}/api/v1/triage"
        payload: Dict[str, Any] = {
            "title": title.strip(),
            "body": (body or "").strip(),
            "state": state or "open"
        }
        if repository:
            payload["repository"] = repository.strip()
        if issue_number:
            payload["issue_number"] = int(issue_number)
        if labels:
            payload["labels"] = labels
        if url:
            payload["url"] = url.strip()
        if author:
            payload["author"] = author.strip()
        if metadata:
            payload["metadata"] = metadata

        try:
            res = self.session.post(endpoint, json=payload, timeout=self.timeout)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if "application/json" in res.headers.get("content-type", "") else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(msg, status_code=res.status_code, details=err_data)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Backend offline at {self.base_url}. Is FastAPI running?", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Failed to submit issue for triage: {str(e)}")

    def triage_batch(self, issues: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Submits multiple issues concurrently for batch triage.

        Returns:
            Dict[str, Any]: BatchTriageResponse dictionary.
        """
        endpoint = f"{self.base_url}/api/v1/triage/batch"
        try:
            res = self.session.post(endpoint, json={"issues": issues}, timeout=self.timeout * 2)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if "application/json" in res.headers.get("content-type", "") else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(msg, status_code=res.status_code, details=err_data)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Backend offline at {self.base_url}.", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Batch triage failed: {str(e)}")


    def validate_github_repo(self, repo_url: str) -> Dict[str, Any]:
        """
        Validates GitHub repository URL and retrieves repository metadata.

        Args:
            repo_url: Repository URL or slug (e.g., 'https://github.com/pallets/flask').

        Returns:
            Dict[str, Any]: GitHubRepoInfoResponse data.
        """
        endpoint = f"{self.base_url}/api/v1/github/validate"
        try:
            res = self.session.post(endpoint, json={"repo_url": repo_url}, timeout=self.timeout)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if "application/json" in res.headers.get("content-type", "") else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(msg, status_code=res.status_code, details=err_data)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Backend offline at {self.base_url}.", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Failed to validate repository: {str(e)}")

    def fetch_github_issues(
        self,
        repo_url: str,
        state: str = "open",
        max_issues: int = 30,
        labels: Optional[List[str]] = None,
        since: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Fetches authentic GitHub issues from a repository.

        Args:
            repo_url: Repository URL or slug.
            state: Issue state ('open', 'closed', 'all').
            max_issues: Issue count limit.
            labels: Optional labels list.
            since: Optional date string.

        Returns:
            Dict[str, Any]: GitHubFetchIssuesResponse data.
        """
        endpoint = f"{self.base_url}/api/v1/github/issues"
        payload: Dict[str, Any] = {
            "repo_url": repo_url,
            "state": state,
            "max_issues": max_issues
        }
        if labels:
            payload["labels"] = labels
        if since:
            payload["since"] = since

        try:
            res = self.session.post(endpoint, json=payload, timeout=self.timeout * 2)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if "application/json" in res.headers.get("content-type", "") else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(msg, status_code=res.status_code, details=err_data)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Backend offline at {self.base_url}.", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Failed to fetch GitHub issues: {str(e)}")

    def triage_github_repo(
        self,
        repo_url: str,
        state: str = "open",
        max_issues: int = 30,
        labels: Optional[List[str]] = None,
        since: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Fetches repository issues and executes end-to-end ML triage analysis.

        Args:
            repo_url: Repository URL or slug.
            state: Issue state ('open', 'closed', 'all').
            max_issues: Issue count limit (max 100).
            labels: Optional labels list.
            since: Optional date string.

        Returns:
            Dict[str, Any]: GitHubRepoTriageResponse data.
        """
        endpoint = f"{self.base_url}/api/v1/github/triage"
        payload: Dict[str, Any] = {
            "repo_url": repo_url,
            "state": state,
            "max_issues": max_issues
        }
        if labels:
            payload["labels"] = labels
        if since:
            payload["since"] = since

        try:
            res = self.session.post(endpoint, json=payload, timeout=self.timeout * 3)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if "application/json" in res.headers.get("content-type", "") else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(msg, status_code=res.status_code, details=err_data)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Backend offline at {self.base_url}.", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Repository triage failed: {str(e)}")


    def get_analytics_report(
        self,
        issues: Optional[List[Dict[str, Any]]] = None,
        repo_url: Optional[str] = None,
        repository: str = "Repository Backlog"
    ) -> Dict[str, Any]:
        """
        Generates comprehensive repository intelligence report.

        Args:
            issues: Optional list of issues or triage records.
            repo_url: Optional GitHub repository URL.
            repository: Display name.

        Returns:
            Dict[str, Any]: RepositoryIntelligenceReport data.
        """
        endpoint = f"{self.base_url}/api/v1/analytics/report"
        payload = {
            "repository": repository,
            "issues": issues or [],
            "repo_url": repo_url
        }
        try:
            res = self.session.post(endpoint, json=payload, timeout=self.timeout * 3)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if "application/json" in res.headers.get("content-type", "") else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(msg, status_code=res.status_code, details=err_data)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Backend offline at {self.base_url}.", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Failed to fetch intelligence report: {str(e)}")

    def export_analytics(
        self,
        issues: List[Dict[str, Any]],
        format_type: str = "json",
        repository: str = "repository"
    ) -> Dict[str, Any]:
        """
        Exports issues dataset in CSV or JSON format.

        Returns:
            Dict[str, Any]: ExportResponse containing file content and filename.
        """
        endpoint = f"{self.base_url}/api/v1/analytics/export"
        payload = {
            "format": format_type,
            "issues": issues,
            "repository": repository
        }
        try:
            res = self.session.post(endpoint, json=payload, timeout=self.timeout)
            if res.status_code == 200:
                return res.json()
            err_data = res.json() if "application/json" in res.headers.get("content-type", "") else {}
            msg = err_data.get("message") or err_data.get("detail") or f"HTTP {res.status_code}"
            raise APIClientError(msg, status_code=res.status_code, details=err_data)
        except requests.exceptions.ConnectionError:
            raise APIClientError(f"Backend offline at {self.base_url}.", status_code=503)
        except Exception as e:
            if isinstance(e, APIClientError):
                raise
            raise APIClientError(f"Export failed: {str(e)}")
