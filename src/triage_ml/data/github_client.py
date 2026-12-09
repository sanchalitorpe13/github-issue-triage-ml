"""
Production GitHub REST API Client & Normalization Layer.
Fetches issues, extracts metadata, validates repository targets, handles
pagination, rate limits, and authentication securely without exposing credentials.
"""
import copy
import hashlib
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import requests

from config.settings import redact_secrets, settings
from src.triage_ml.utils.logger import get_logger

logger = get_logger("github_client")


class _ResponseTTLCache:
    """Thread-safe bounded TTL cache to avoid repeated GitHub REST API calls."""

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 50):
        self.ttl_seconds = max(0, ttl_seconds)
        self.max_entries = max(1, max_entries)
        self._store: Dict[Tuple[Any, ...], Tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: Tuple[Any, ...]) -> Optional[Any]:
        if self.ttl_seconds <= 0:
            return None
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None
            expires_at, payload = entry
            if time.monotonic() > expires_at:
                del self._store[key]
                return None
            return copy.deepcopy(payload)

    def set(self, key: Tuple[Any, ...], value: Any) -> None:
        if self.ttl_seconds <= 0:
            return
        with self._lock:
            if len(self._store) >= self.max_entries:
                oldest_key = min(self._store.keys(), key=lambda k: self._store[k][0])
                del self._store[oldest_key]
            self._store[key] = (time.monotonic() + self.ttl_seconds, copy.deepcopy(value))

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class GitHubClientError(Exception):
    """Base exception for all GitHub API client errors."""
    def __init__(self, message: str, status_code: Optional[int] = None, details: Any = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details


class GitHubInvalidURLError(GitHubClientError):
    """Raised when a provided repository URL or slug is malformed or invalid."""
    pass


class GitHubNotFoundError(GitHubClientError):
    """Raised when repository or resource is not found (HTTP 404)."""
    pass


class GitHubRateLimitError(GitHubClientError):
    """Raised when GitHub API rate limits are exhausted (HTTP 403 / 429)."""
    pass


class GitHubAuthError(GitHubClientError):
    """Raised when GitHub authentication fails or access is forbidden (HTTP 401 / 403)."""
    pass


def parse_github_repo_url(url_or_slug: str) -> Dict[str, str]:
    """
    Parses and strictly validates a GitHub repository URL or slug.

    Supports:
        - https://github.com/owner/repo
        - https://github.com/owner/repo/
        - https://github.com/owner/repo/issues
        - https://github.com/owner/repo/issues/123
        - http://github.com/owner/repo
        - github.com/owner/repo
        - owner/repo

    Returns:
        Dict[str, str]: Validated metadata with keys 'owner', 'repo', 'full_name', 'html_url'.

    Raises:
        GitHubInvalidURLError: If input is empty, points to unauthorized host, or fails validation.
    """
    if not url_or_slug or not isinstance(url_or_slug, str):
        raise GitHubInvalidURLError("Repository URL or slug cannot be empty.")

    raw = url_or_slug.strip()

    # Prepend https scheme if missing but looks like github.com domain
    if raw.startswith("github.com/"):
        raw = "https://" + raw

    # Check if raw input is simply owner/repo format
    if "/" in raw and not raw.startswith("http://") and not raw.startswith("https://"):
        if "//" in raw:
            raise GitHubInvalidURLError(f"Malformed repository format '{url_or_slug}'. Consecutive slashes '//' are not allowed.")
        parts = [p.strip() for p in raw.split("/")]
        if len(parts) == 2 and parts[0] and parts[1]:
            owner, repo = parts[0], parts[1]
        else:
            raise GitHubInvalidURLError(f"Malformed repository format '{url_or_slug}'. Expected 'owner/repo'.")
    else:
        try:
            parsed = urlparse(raw)
        except Exception as e:
            raise GitHubInvalidURLError(f"Cannot parse repository URL: {e}")

        # Check for consecutive slashes in path
        if "//" in parsed.path:
            raise GitHubInvalidURLError(f"Malformed repository URL '{url_or_slug}'. Consecutive slashes '//' are not allowed in path.")

        # Strict host check to prevent SSRF and arbitrary external API requests
        netloc = parsed.netloc.lower()
        if netloc not in ["github.com", "www.github.com", "api.github.com"]:
            raise GitHubInvalidURLError(
                f"Unsupported host '{parsed.netloc}'. Only official GitHub URLs ('github.com') are supported."
            )

        # Path segments extraction
        path = parsed.path.strip("/")
        parts = [p for p in path.split("/") if p]

        if api_prefix := (netloc == "api.github.com" and len(parts) >= 3 and parts[0] == "repos"):
            owner, repo = parts[1], parts[2]
        elif len(parts) >= 2:
            owner, repo = parts[0], parts[1]
        else:
            raise GitHubInvalidURLError(
                f"URL '{url_or_slug}' does not contain both repository owner and repository name."
            )

    # Clean repo name (strip .git suffix if present)
    if repo.endswith(".git"):
        repo = repo[:-4]

    # Validate owner and repo naming characters against GitHub rules
    # GitHub username: alphanumeric and single hyphens, 1-39 chars
    # GitHub repo: alphanumeric, hyphens, underscores, dots, 1-100 chars
    owner_pattern = r"^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,38})$"
    repo_pattern = r"^[a-zA-Z0-9_.-]{1,100}$"

    if not re.match(owner_pattern, owner):
        raise GitHubInvalidURLError(
            f"Invalid GitHub owner/organization name '{owner}'. Owner names must be alphanumeric and up to 39 characters."
        )

    if not re.match(repo_pattern, repo):
        raise GitHubInvalidURLError(
            f"Invalid repository name '{repo}'. Repository names must be alphanumeric or contain '_', '-', '.', up to 100 characters."
        )

    full_name = f"{owner}/{repo}"
    html_url = f"https://github.com/{owner}/{repo}"

    return {
        "owner": owner,
        "repo": repo,
        "full_name": full_name,
        "html_url": html_url
    }


class GitHubClient:
    """Production client for the GitHub REST API v3 with security, caching, rate limiting, and retries."""

    def __init__(self, token: Optional[str] = None, cache_ttl: Optional[int] = None):
        self.token = token if token is not None else settings.GITHUB_TOKEN
        self.session = requests.Session()
        self.session.headers.update(settings.get_github_headers(token=self.token))
        ttl = settings.GITHUB_CACHE_TTL_SECONDS if cache_ttl is None else cache_ttl
        self._cache = _ResponseTTLCache(
            ttl_seconds=ttl,
            max_entries=settings.GITHUB_CACHE_MAX_ENTRIES,
        )

    def __repr__(self) -> str:
        """Safe representation that never exposes credentials."""
        is_auth = bool(self.token and self.token.strip() and "your_github" not in self.token)
        return f"GitHubClient(authenticated={is_auth})"

    def _auth_scope_key(self) -> str:
        """Hashes token presence so different auth scopes never collide in cache without storing secrets."""
        if not self.token or not self.token.strip() or "your_github" in self.token:
            return "anon"
        return hashlib.sha256(self.token.strip().encode("utf-8")).hexdigest()[:12]

    def clear_cache(self) -> None:
        """Clears cached GitHub API responses."""
        self._cache.clear()

    def get_rate_limit(self) -> Dict[str, Any]:
        """
        Queries remaining GitHub API rate limits.

        Returns:
            Dict[str, Any]: Rate limit status information.
        """
        url = f"{settings.GITHUB_API_BASE}/rate_limit"
        try:
            res = self.session.get(url, timeout=settings.API_TIMEOUT)
            if res.status_code == 200:
                data = res.json().get("resources", {}).get("core", {})
                return {
                    "limit": data.get("limit", 60),
                    "remaining": data.get("remaining", 0),
                    "reset_epoch": data.get("reset", 0),
                    "authenticated": bool(self.token and "your_github" not in self.token)
                }
            return {"error": f"HTTP {res.status_code}", "remaining": 0}
        except Exception as e:
            logger.warning(f"Unable to query rate limit: {e}")
            return {"error": str(e), "remaining": 0}

    def get_repository(self, owner: str, repo: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Fetches repository metadata from GitHub REST API.

        Args:
            owner: Repository owner/org.
            repo: Repository name.
            use_cache: Whether to reuse TTL-cached response if available.

        Returns:
            Dict[str, Any]: Standardized repository information.

        Raises:
            GitHubNotFoundError: If repository does not exist or is deleted.
            GitHubAuthError: If authentication fails.
            GitHubRateLimitError: If rate limit exceeded.
            GitHubClientError: On network or server error.
        """
        cache_key = ("repo", owner.lower(), repo.lower(), self._auth_scope_key())
        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        url = f"{settings.GITHUB_API_BASE}/repos/{owner}/{repo}"
        try:
            res = self.session.get(url, timeout=settings.API_TIMEOUT)
            if res.status_code == 200:
                d = res.json()
                repo_payload = {
                    "owner": d.get("owner", {}).get("login", owner),
                    "name": d.get("name", repo),
                    "full_name": d.get("full_name", f"{owner}/{repo}"),
                    "html_url": d.get("html_url", f"https://github.com/{owner}/{repo}"),
                    "description": d.get("description") or "No description provided.",
                    "open_issues_count": d.get("open_issues_count", 0),
                    "stars_count": d.get("stargazers_count", 0),
                    "forks_count": d.get("forks_count", 0),
                    "language": d.get("language") or "Not specified",
                    "is_private": d.get("private", False),
                    "default_branch": d.get("default_branch", "main"),
                    "topics": d.get("topics", [])
                }
                if use_cache:
                    self._cache.set(cache_key, repo_payload)
                return repo_payload
            elif res.status_code == 404:
                raise GitHubNotFoundError(
                    f"Repository '{owner}/{repo}' not found on GitHub. Verify the name or permissions.",
                    status_code=404
                )
            elif res.status_code == 401:
                raise GitHubAuthError("GitHub authentication failed. Check your GITHUB_TOKEN.", status_code=401)
            elif res.status_code in [403, 429]:
                # Inspect rate limit header
                remaining = res.headers.get("X-RateLimit-Remaining")
                if remaining == "0":
                    reset_time = res.headers.get("X-RateLimit-Reset", "soon")
                    raise GitHubRateLimitError(
                        f"GitHub API rate limit exceeded. Reset epoch: {reset_time}. Provide a GITHUB_TOKEN for 5,000 req/hr.",
                        status_code=429
                    )
                raise GitHubAuthError(f"Access to '{owner}/{repo}' is forbidden.", status_code=403)
            else:
                raise GitHubClientError(
                    f"GitHub API returned HTTP {res.status_code} when querying repository '{owner}/{repo}'.",
                    status_code=res.status_code
                )
        except requests.exceptions.Timeout:
            raise GitHubClientError(f"Connection to GitHub API timed out after {settings.API_TIMEOUT}s.", status_code=504)
        except requests.exceptions.ConnectionError:
            raise GitHubClientError("Failed to establish connection to GitHub API.", status_code=502)

    def fetch_issues(
        self,
        owner: str,
        repo: str,
        state: str = "open",
        max_issues: int = 30,
        page_size: int = 30,
        labels: Optional[List[str]] = None,
        since: Optional[str] = None,
        use_cache: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Fetches authentic GitHub issues with pagination, rate limit awareness,
        and pull request exclusion.

        Args:
            owner: Repository owner.
            repo: Repository name.
            state: Issue state ('open', 'closed', or 'all').
            max_issues: Maximum total issues to collect (capped at 100).
            page_size: Issues to request per API page (max 100).
            labels: Optional list of label names to filter by.
            since: Optional ISO 8601 date string (e.g. '2026-01-01T00:00:00Z').
            use_cache: Whether to reuse TTL-cached response if available.

        Returns:
            List[Dict[str, Any]]: List of normalized, pure issue dictionaries.
        """
        max_issues = max(1, min(max_issues, 100))
        page_size = max(1, min(page_size, max_issues, 100))
        labels_key = tuple(sorted(labels)) if labels else ()
        cache_key = ("issues", owner.lower(), repo.lower(), state, max_issues, labels_key, since or "", self._auth_scope_key())
        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        url = f"{settings.GITHUB_API_BASE}/repos/{owner}/{repo}/issues"
        issues: List[Dict[str, Any]] = []
        page = 1

        logger.info(f"Fetching up to {max_issues} issues for {owner}/{repo} (state={state})...")

        while len(issues) < max_issues:
            params: Dict[str, Any] = {
                "state": state,
                "per_page": page_size,
                "page": page
            }
            if labels:
                params["labels"] = ",".join(labels)
            if since:
                params["since"] = since

            # Transient failure retry (up to 2 retries)
            response = None
            for attempt in range(2):
                try:
                    response = self.session.get(url, params=params, timeout=settings.API_TIMEOUT)
                    break
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as conn_err:
                    if attempt == 1:
                        raise GitHubClientError(f"GitHub API connection failed: {conn_err}", status_code=504)
                    time.sleep(1.0)

            if response is None:
                break

            if response.status_code == 404:
                raise GitHubNotFoundError(f"Repository '{owner}/{repo}' not found on GitHub.", status_code=404)
            elif response.status_code == 401:
                raise GitHubAuthError("GitHub authentication failed. Check GITHUB_TOKEN.", status_code=401)
            elif response.status_code in [403, 429]:
                rem = response.headers.get("X-RateLimit-Remaining")
                if rem == "0":
                    raise GitHubRateLimitError("GitHub API rate limit exceeded.", status_code=429)
                raise GitHubAuthError(f"Access forbidden for '{owner}/{repo}'.", status_code=403)
            elif response.status_code != 200:
                raise GitHubClientError(f"GitHub API error: HTTP {response.status_code}", status_code=response.status_code)

            page_data = response.json()
            if not page_data or not isinstance(page_data, list):
                break

            for item in page_data:
                # Exclude Pull Requests (GitHub issues API includes PRs with 'pull_request' key)
                if "pull_request" in item:
                    continue

                # Normalized label list
                raw_labels = item.get("labels", [])
                label_names = [
                    lbl["name"] for lbl in raw_labels
                    if isinstance(lbl, dict) and "name" in lbl and lbl["name"]
                ]

                # Author username
                user_info = item.get("user")
                author_login = user_info.get("login") if isinstance(user_info, dict) else "unknown"

                # Assignee names
                assignee_names = [
                    a["login"] for a in item.get("assignees", [])
                    if isinstance(a, dict) and "login" in a
                ]

                # Milestone
                ms = item.get("milestone")
                milestone_title = ms.get("title") if isinstance(ms, dict) else None

                issue_number = item.get("number")
                title_text = item.get("title") or f"[Untitled Issue #{issue_number or '?'}]"
                body_text = item.get("body") or ""

                issues.append({
                    "id": item.get("id"),
                    "number": issue_number,
                    "repository": f"{owner}/{repo}",
                    "title": title_text.strip(),
                    "body": body_text,
                    "state": item.get("state", "open"),
                    "labels": label_names,
                    "author": author_login,
                    "assignees": assignee_names,
                    "comments_count": item.get("comments", 0),
                    "milestone": milestone_title,
                    "html_url": item.get("html_url", f"https://github.com/{owner}/{repo}/issues/{issue_number}"),
                    "created_at": item.get("created_at", ""),
                    "updated_at": item.get("updated_at", ""),
                    "closed_at": item.get("closed_at")
                })

                if len(issues) >= max_issues:
                    break

            # If page returned fewer items than requested, we reached the end
            if len(page_data) < page_size:
                break

            page += 1

        if use_cache:
            self._cache.set(cache_key, issues)
        logger.info(f"Retrieved {len(issues)} pure issues from {owner}/{repo}")
        return issues


def normalize_github_issue_for_triage(raw_issue: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalizes a fetched GitHub issue dictionary into the structured payload
    required by TriageEngine.analyze_issue.

    Args:
        raw_issue: Raw or parsed issue dictionary from GitHub API.

    Returns:
        Dict[str, Any]: Standardized parameters ready for TriageEngine.
    """
    issue_num = raw_issue.get("number") or raw_issue.get("id")
    title = str(raw_issue.get("title") or f"[Untitled Issue #{issue_num or '?'}]").strip()
    body = str(raw_issue.get("body") or "")

    metadata = {
        "repository": raw_issue.get("repository", ""),
        "author": raw_issue.get("author", "unknown"),
        "existing_labels": raw_issue.get("labels", []),
        "state": raw_issue.get("state", "open"),
        "url": raw_issue.get("html_url", ""),
        "comments_count": raw_issue.get("comments_count", 0),
        "created_at": raw_issue.get("created_at", ""),
        "milestone": raw_issue.get("milestone"),
        "assignees": raw_issue.get("assignees", [])
    }

    return {
        "title": title,
        "body": body,
        "issue_id": issue_num,
        "metadata": metadata
    }
