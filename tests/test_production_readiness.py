"""
Phase 9: Production Readiness, Security, Performance, Docker & CI Verification Tests.
Validates:
- Production configuration & safe CORS handling
- Secret redaction in logs and safe client representations
- Sliding-window API rate limiting & security headers
- Liveness (/health/live) & Readiness (/health/ready) probes (including 503 degraded state)
- Sanitized 500 error responses (no stack traces or paths leaked)
- GitHubClient TTL response caching & custom token isolation
- Inference latency telemetry
- Dockerfiles, .dockerignore, docker-compose.yml, and GitHub Actions CI structural checks
"""
import logging
import os
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.dependencies import get_triage_engine
from app.main import app, create_app
from app.middleware import RateLimitMiddleware, SecurityHeadersMiddleware
from config.settings import ROOT_DIR, Settings, redact_secrets
from src.triage_ml.data.github_client import GitHubClient
from src.triage_ml.models.predictor import IssuePredictor
from src.triage_ml.utils.logger import SensitiveDataFilter


class TestPhase9ProductionReadiness(unittest.TestCase):
    """Test suite for Phase 9 production hardening, security, and deployment configs."""

    def setUp(self):
        self.client = TestClient(app)

    # =========================================================================
    # 1. Production Configuration & CORS Security Tests
    # =========================================================================

    def test_cors_safety_disables_credentials_on_wildcard(self):
        """Verify wildcard '*' CORS origin disables allow_credentials per spec."""
        with patch.dict(os.environ, {"CORS_ORIGINS": "*"}):
            s = Settings()
            origins, allow_creds = s.get_cors_config()
            self.assertEqual(origins, ["*"])
            self.assertFalse(allow_creds)

    def test_cors_explicit_origins_enables_credentials(self):
        """Verify explicit origins allow credentials safely."""
        with patch.dict(os.environ, {"CORS_ORIGINS": "http://localhost:8501,https://app.example.com"}):
            s = Settings()
            origins, allow_creds = s.get_cors_config()
            self.assertEqual(origins, ["http://localhost:8501", "https://app.example.com"])
            self.assertTrue(allow_creds)

    def test_production_env_detection(self):
        """Verify APP_ENV=production triggers is_production property."""
        s = Settings()
        with patch.dict(os.environ, {"APP_ENV": "production"}):
            self.assertTrue(s.is_production)
        with patch.dict(os.environ, {"APP_ENV": "development"}):
            self.assertFalse(s.is_production)

    # =========================================================================
    # 2. Secret Redaction & Authentication Security Tests
    # =========================================================================

    def test_redact_secrets_masks_github_tokens(self):
        """Verify GitHub PATs and Bearer/token strings are masked cleanly."""
        fake_ghp = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        fake_pat = "github_pat_" + "11ABCDEFG_0123456789abcdefghijklmnopqrstuvwxyz"
        raw = f"Auth failed with {fake_ghp} and {fake_pat} using Authorization: token secret_value_12345"
        sanitized = redact_secrets(raw)

        self.assertNotIn(fake_ghp, sanitized)
        self.assertNotIn(fake_pat, sanitized)
        self.assertNotIn("secret_value_12345", sanitized)
        self.assertIn("[REDACTED]", sanitized)

    def test_sensitive_data_log_filter(self):
        """Verify logging filter strips secrets before records reach stdout."""
        log_filter = SensitiveDataFilter()
        fake_token = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
        record = logging.LogRecord(
            name="test_sec",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Header used: token %s",
            args=(fake_token,),
            exc_info=None,
        )
        log_filter.filter(record)
        rendered = record.getMessage()
        self.assertNotIn(fake_token, rendered)
        self.assertIn("[REDACTED]", rendered)

    def test_github_client_safe_repr_and_token_isolation(self):
        """Verify GitHubClient never exposes its token in repr and applies custom token headers."""
        custom_tok = "ghp_" + "CustomTokenValue1234567890abcdefghij"
        gh = GitHubClient(token=custom_tok)
        self.assertNotIn(custom_tok, repr(gh))
        self.assertEqual(repr(gh), "GitHubClient(authenticated=True)")
        self.assertEqual(gh.session.headers.get("Authorization"), f"token {custom_tok}")

        anon = GitHubClient(token="")
        self.assertEqual(repr(anon), "GitHubClient(authenticated=False)")

    # =========================================================================
    # 3. Rate Limiting, Security Headers & Health Probes Tests
    # =========================================================================

    def test_security_headers_and_latency_telemetry(self):
        """Verify SecurityHeadersMiddleware attaches security headers and latency metric."""
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")
        self.assertIn("X-Process-Time-Ms", res.headers)
        self.assertGreaterEqual(float(res.headers["X-Process-Time-Ms"]), 0.0)

    def test_liveness_and_readiness_probes(self):
        """Verify /health/live and /health/ready endpoints behave properly."""
        live_res = self.client.get("/health/live")
        self.assertEqual(live_res.status_code, 200)
        self.assertEqual(live_res.json()["status"], "alive")

        ready_res = self.client.get("/health/ready")
        self.assertEqual(ready_res.status_code, 200)
        self.assertEqual(ready_res.json()["status"], "ready")
        self.assertTrue(ready_res.json()["model_loaded"])

    def test_readiness_probe_returns_503_when_model_unavailable(self):
        """Verify /health/ready returns 503 Service Unavailable if model fails to load."""
        mock_engine = MagicMock()
        mock_engine.predictor.is_ready.return_value = False
        app.dependency_overrides[get_triage_engine] = lambda: mock_engine
        try:
            res = self.client.get("/health/ready")
            self.assertEqual(res.status_code, 503)
            self.assertEqual(res.json()["error"], "HTTPException")
        finally:
            app.dependency_overrides.clear()

    def test_rate_limiter_enforces_quota_and_exempts_health(self):
        """Verify RateLimitMiddleware blocks excess calls with 429 and exempts /health."""
        limited_app = FastAPI()
        limited_app.add_middleware(RateLimitMiddleware, max_requests=2, window_seconds=60, enabled=True)

        @limited_app.get("/health")
        def health_probe():
            return {"status": "ok"}

        @limited_app.get("/api/v1/test")
        def test_ep():
            return {"ok": True}

        tc = TestClient(limited_app)

        # Health should never be throttled even above limit
        for _ in range(5):
            self.assertEqual(tc.get("/health").status_code, 200)

        # First two API requests succeed with rate-limit headers
        r1 = tc.get("/api/v1/test")
        r2 = tc.get("/api/v1/test")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.headers.get("X-RateLimit-Remaining"), "0")

        # Third request exceeds quota -> 429
        r3 = tc.get("/api/v1/test")
        self.assertEqual(r3.status_code, 429)
        self.assertEqual(r3.json()["error"], "RateLimitExceeded")
        self.assertIn("Retry-After", r3.headers)

    def test_sanitized_internal_error_response(self):
        """Verify internal errors return generic message without stack traces or internal paths."""
        mock_engine = MagicMock()
        mock_engine.analyze_issue.side_effect = RuntimeError("C:\\secret\\path\\crash_internal_detail")
        app.dependency_overrides[get_triage_engine] = lambda: mock_engine
        try:
            res = self.client.post("/api/v1/triage", json={"title": "Test error handling"})
            self.assertEqual(res.status_code, 500)
            body_text = res.text
            self.assertNotIn("C:\\secret\\path", body_text)
            self.assertNotIn("crash_internal_detail", body_text)
            self.assertIn("internal error", res.json()["message"].lower())
        finally:
            app.dependency_overrides.clear()

    # =========================================================================
    # 4. Performance & Caching Tests
    # =========================================================================

    @patch("requests.Session.get")
    def test_github_client_ttl_caching_avoids_duplicate_calls(self, mock_get):
        """Verify repeated identical repository queries hit in-memory TTL cache."""
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "owner": {"login": "pallets"},
            "name": "flask",
            "full_name": "pallets/flask",
            "html_url": "https://github.com/pallets/flask",
            "open_issues_count": 10,
            "stargazers_count": 50000,
            "forks_count": 10000,
        }
        mock_get.return_value = mock_res

        gh = GitHubClient(token="", cache_ttl=120)
        first = gh.get_repository("pallets", "flask")
        second = gh.get_repository("pallets", "flask")

        self.assertEqual(first["full_name"], "pallets/flask")
        self.assertEqual(second["full_name"], "pallets/flask")
        # HTTP GET should be executed only once because second call used TTL cache
        self.assertEqual(mock_get.call_count, 1)

    def test_predictor_measures_inference_latency(self):
        """Verify IssuePredictor reports inference_time_ms telemetry."""
        predictor = IssuePredictor()
        if predictor.is_ready():
            res = predictor.predict(title="Application crashes with KeyError on startup")
            self.assertIn("inference_time_ms", res)
            self.assertGreaterEqual(res["inference_time_ms"], 0.0)

    # =========================================================================
    # 5. Docker & CI/CD Configuration Structural Validation
    # =========================================================================

    def test_docker_files_security_and_structure(self):
        """Verify Dockerfiles, .dockerignore, and docker-compose follow security best practices."""
        dockerignore = (ROOT_DIR / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn(".env", dockerignore)
        self.assertIn("backup/", dockerignore)
        self.assertIn("scripts/fetch_issues.py", dockerignore)

        for df_name in ["Dockerfile.api", "Dockerfile.dashboard"]:
            df_path = ROOT_DIR / df_name
            self.assertTrue(df_path.exists(), f"{df_name} missing")
            content = df_path.read_text(encoding="utf-8")
            self.assertIn("USER appuser", content)
            self.assertIn("HEALTHCHECK", content)
            self.assertNotIn("COPY .env", content)

        compose_text = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("Dockerfile.api", compose_text)
        self.assertIn("Dockerfile.dashboard", compose_text)
        self.assertIn("TRIAGE_API_URL: http://api:8000", compose_text)
        self.assertIn("condition: service_healthy", compose_text)

    def test_ci_workflow_security_and_jobs(self):
        """Verify GitHub Actions CI workflow has least-privilege permissions and required jobs."""
        ci_path = ROOT_DIR / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.exists(), "CI workflow file missing")
        ci_text = ci_path.read_text(encoding="utf-8")
        self.assertIn("contents: read", ci_text)
        self.assertIn("unittest discover", ci_text)
        self.assertIn("Dockerfile.api", ci_text)
        self.assertIn("Dockerfile.dashboard", ci_text)
        self.assertIn("push: false", ci_text)


if __name__ == "__main__":
    unittest.main()
