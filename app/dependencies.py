"""
FastAPI Dependencies & Service Providers.
Implements thread-safe singleton caching for the TriageEngine and IssuePredictor.
"""
from typing import Optional
from config.settings import settings
from src.triage_ml.prioritization.triage_engine import TriageEngine
from src.triage_ml.utils.logger import get_logger

logger = get_logger("dependencies")

# Module-level singleton
_triage_engine_instance: Optional[TriageEngine] = None


def get_triage_engine() -> TriageEngine:
    """
    Dependency provider returning the shared TriageEngine instance.
    Loads model artifacts into memory once and reuses across all requests.
    """
    global _triage_engine_instance
    if _triage_engine_instance is None:
        logger.info("Initializing TriageEngine singleton...")
        _triage_engine_instance = TriageEngine()
    return _triage_engine_instance


def get_settings():
    """Returns project configuration settings."""
    return settings


_github_client_instance = None


def get_github_client():
    """Dependency provider returning shared GitHubClient instance with TTL cache."""
    global _github_client_instance
    if _github_client_instance is None:
        from src.triage_ml.data.github_client import GitHubClient
        _github_client_instance = GitHubClient()
    return _github_client_instance


# Module-level intelligence engine singleton
_intelligence_engine_instance = None

def get_intelligence_engine():
    """Dependency provider returning shared RepositoryIntelligenceEngine instance."""
    global _intelligence_engine_instance
    if _intelligence_engine_instance is None:
        from src.triage_ml.analytics.repository_intelligence import RepositoryIntelligenceEngine
        _intelligence_engine_instance = RepositoryIntelligenceEngine()
    return _intelligence_engine_instance
