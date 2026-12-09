# GitHub Issue Triage ML

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-97%2F97%20Passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)]()

An enterprise-ready, production-grade **Repository Intelligence & AI-Powered Issue Management Platform** that automatically classifies, prioritizes, analyzes, and summarizes GitHub issues using Natural Language Processing (NLP), Machine Learning, and explainable heuristics.

Designed for open-source maintainers and engineering teams, the platform eliminates manual triage overhead by predicting issue categories, computing multidimensional priority and blast-radius severity scores, tracking repository health over time, identifying bottlenecks and potential duplicate issues, and providing exportable intelligence reports.

---

## 🌟 Key Features

- **Empirically-Validated NLP Classification:** TF-IDF n-gram feature extraction (unigrams + bigrams) paired with a **Complement Naive Bayes** classifier tuned for imbalanced software issue corpora (`Bug`, `Feature`, `Documentation`, `Question`).
- **Multidimensional Priority & Severity Engine:** Transparent rule-based heuristic scoring (0–100) assigning priority tiers (`P0` to `P4`), SLA windows, 5-dimensional blast-radius severity, negation-aware triggers, and operational urgency detection.
- **Real-Time GitHub Repository Connector:** Direct REST API v3 integration with any public or private repository. Enforces SSRF host checks, excludes pull requests, applies TTL response caching, and handles rate limits and pagination gracefully.
- **Repository Intelligence & Health Scoring (Phase 8):**
  - **Repository Health Score (0–100):** Explainable health index (`Healthy`, `Moderate Risk`, `Needs Attention`, `Critical`) factoring P0/P1 backlogs, 60-day stale issues, label completeness, description quality, and resolution velocity.
  - **Backlog Risk & Bottleneck Detection:** Detects unresolved critical blockers, high-priority accumulation, stale issues, discussion deadlocks (8+ comments), and category imbalances.
  - **Related Issue & Duplicate Discovery:** Uses TF-IDF cosine similarity across issue titles and descriptions to suggest potential duplicate reports for human review.
  - **Time-Series Trend Analysis & AI Executive Summary:** Aggregates daily/weekly inflow, closure velocity, and backlog trajectory into grounded executive briefings and CSV/JSON exports.
- **Production FastAPI REST API & Security Hardening (Phases 5 & 9):**
  - Versioned `/api/v1` endpoints with Pydantic V2 validation, lifespan model preloading, and legacy `/predict` compatibility.
  - Sliding-window IP rate limiting, HTTP security headers, secret redaction log filters, structured JSON logging, and Kubernetes-ready `/health/live` & `/health/ready` probes.
- **Interactive Midnight Streamlit Dashboard (Phases 6–8):** Dark-themed UI featuring single issue analysis, live GitHub repository triage, interactive Altair analytics, model transparency views, and one-click CSV/JSON report downloads.
- **Strict Methodological Honesty:** Clearly distinguishes supervised ML category predictions from heuristic priority scoring (`is_heuristic: true`) and reports verified evaluation metrics without fabrication.

---

## 🧰 Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Runtime** | Python 3.10+ |
| **Machine Learning & NLP** | Scikit-learn (`ComplementNB`, `TfidfVectorizer`), Pandas, NumPy, Joblib, Regex |
| **Backend API** | FastAPI, Uvicorn, Pydantic V2, Custom Rate-Limit & Security Middleware |
| **Frontend Dashboard** | Streamlit, Altair (Midnight Dark Theme), Requests |
| **External Integrations** | GitHub REST API v3 (TTL Cached Client) |
| **Containerization & CI/CD** | Docker, Docker Compose, GitHub Actions (`flake8`, `compileall`, secret scan, matrix `unittest`, Docker build checks) |

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Client["Presentation & Client Layer"]
        UI["Streamlit Dashboard (:8501)"]
        CLI["Maintainer / CI/CD CLI"]
    end

    subgraph API["FastAPI Backend (:8000)"]
        Middleware["Security Headers, Latency Telemetry & Rate Limiter"]
        FastAPI["FastAPI Application (app/main.py)"]
        Routers["Routers: /triage, /github, /analytics, /model/info, /health/live|ready"]
        ClientLib["TriageAPIClient (app/client.py)"]
    end

    subgraph CoreML["Intelligent Triage & Analytics (src/triage_ml)"]
        Predictor["IssuePredictor (TF-IDF + ComplementNB)"]
        Scorer["PriorityScorer, SeverityAnalyzer, UrgencyDetector"]
        Intel["RepositoryIntelligenceEngine (Health Score, Trends, Risks, Similarity)"]
        GH["GitHubClient (SSRF Guard, PR Filter, TTL Cache)"]
    end

    subgraph Artifacts["Models & Config"]
        ModelFile["models/issue_type_classifier.joblib & metadata.json"]
        EnvCfg["config/settings.py & .env"]
    end

    UI --> ClientLib
    ClientLib --> Middleware
    CLI --> Middleware
    Middleware --> FastAPI
    FastAPI --> Routers
    Routers --> Predictor
    Routers --> Scorer
    Routers --> Intel
    Routers --> GH
    Predictor --> ModelFile
    FastAPI --> EnvCfg
```

---

## 📂 Repository Structure

```text
github-issue-triage-ml/
├── .github/workflows/ci.yml         # Automated CI pipeline (lint, secret scan, tests, Docker build)
├── app/                             # FastAPI Backend & Streamlit Frontend
│   ├── main.py                      # FastAPI factory, lifespan preload, exception handlers
│   ├── middleware.py                # Security headers, latency telemetry & IP rate limiter
│   ├── schemas.py                   # Pydantic V2 request/response contracts
│   ├── dependencies.py              # Thread-safe singleton service providers
│   ├── client.py                    # Resilient HTTP API client for Streamlit
│   ├── state.py                     # Streamlit session state & deduplication
│   ├── streamlit_app.py             # Streamlit dashboard entrypoint
│   ├── routes/
│   │   ├── health.py                # /, /health, /health/live, /health/ready, /api/v1/health
│   │   ├── model_info.py            # /api/v1/model/info
│   │   ├── triage.py                # /api/v1/triage & /api/v1/triage/batch
│   │   ├── github.py                # /api/v1/github/validate, /repository, /issues, /triage
│   │   └── analytics.py             # /api/v1/analytics/report, /health-score, /risks, /similar, /export
│   ├── ui/                          # Custom Midnight design system & Altair charts
│   └── pages_ui/                    # overview, analyzer, github_repo, analytics, model_info, settings_page
├── backup/original_repo/            # Preserved Phase 1 verified original repository backups (gitignored)
├── config/settings.py               # Environment config, CORS rules, SLAs, secret redaction
├── data/                            # Original datasets, sample_issues.json & processed benchmarks
├── models/                          # Serialized pipeline (.joblib) & evaluation metadata (.json)
├── scripts/                         # Training & legacy CLI scripts
├── src/triage_ml/                   # Core Python library
│   ├── analytics/                   # Metrics, trends, health score, risks, similarity, summaries
│   ├── data/                        # GitHub REST client, normalization, loaders
│   ├── models/                      # Classifier factory, trainer, evaluator, predictor
│   ├── nlp/                         # Text cleaning & TF-IDF vectorization
│   ├── prioritization/              # Priority heuristics, severity, urgency, recommendations
│   └── utils/                       # Secret-redacting JSON/text logger & atomic file I/O
├── tests/                           # Complete 97-test automated verification suite
├── Dockerfile.api                   # Non-root production container for FastAPI backend
├── Dockerfile.dashboard             # Non-root production container for Streamlit dashboard
├── docker-compose.yml               # Multi-container orchestration with healthchecks
├── .dockerignore                    # Excludes secrets, backups, venv, and test caches from images
├── .env.example                     # Safe environment variables template
├── requirements.txt                 # Pinned runtime dependencies
├── setup.py                         # Installable package configuration
└── README.md                        # Project documentation
```

---

## 🚀 Local Setup & Startup

### 1. Install Dependencies

```powershell
git clone https://github.com/sanchalitorpe13/github-issue-triage-ml.git
cd github-issue-triage-ml

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` to `.env` if you want to customize settings or add an optional `GITHUB_TOKEN`:

```powershell
Copy-Item .env.example .env
```

### 2. Start the FastAPI Backend

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **API Root:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc UI:** `http://127.0.0.1:8000/redoc`

### 3. Start the Streamlit Dashboard

In a second terminal:

```powershell
streamlit run app/streamlit_app.py --server.port 8501
```

- **Dashboard UI:** `http://localhost:8501`

---

## 🐳 Docker Setup (Recommended for Production)

Both services are packaged as hardened, non-root `python:3.10-slim` containers orchestrated via `docker-compose.yml`:

```powershell
# Optional: pass a GitHub token via environment (never hardcoded)
$env:GITHUB_TOKEN="your_optional_token"

# Build and start API (:8000) + Dashboard (:8501)
docker compose up --build -d

# Check container health status
docker compose ps

# Tail structured JSON logs
docker compose logs -f api

# Stop containers
docker compose down
```

- The `dashboard` container waits until `api` passes `/health/ready` before starting and connects internally via `TRIAGE_API_URL=http://api:8000`.
- `.dockerignore` blocks `.env*`, `backup/`, `scripts/fetch_issues.py`, and `.git/` from ever entering image layers.

---

## ⚙️ Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | Runtime environment (`development`, `production`, `testing`) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `LOG_FORMAT` | `text` | `text` for readable dev logs, `json` for structured container logs |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | FastAPI bind host and port |
| `CORS_ORIGINS` | `*` (dev) | Comma-separated allowed origins; `allow_credentials` is disabled when `*` is used |
| `RATE_LIMIT_ENABLED` | `true` | Enables sliding-window IP rate limiting |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `120` | Max API requests per minute per client IP (health probes exempt) |
| `GITHUB_TOKEN` | `""` | Optional GitHub PAT (raises API limit from 60 to 5,000 req/hr) |
| `GITHUB_CACHE_TTL_SECONDS` | `300` | In-memory TTL cache duration for GitHub API responses |
| `API_TIMEOUT` | `15` | Timeout (seconds) for outbound GitHub REST API requests |
| `TRIAGE_API_URL` | `http://127.0.0.1:8000` | Backend base URL used by Streamlit (`http://api:8000` in Docker Compose) |

---

## 🔌 API Documentation

### Health & Operational Probes
- `GET /` — API metadata, version, and endpoint directory
- `GET /health` — Basic health check
- `GET /health/live` — Container liveness probe
- `GET /health/ready` — Container readiness probe (returns `200` when model is loaded, `503` otherwise)
- `GET /api/v1/health` — Detailed diagnostic status & supported classes

### Issue Triage & Model Info
- `POST /api/v1/triage` — Single issue classification, confidence, priority (`P0–P4`), severity, urgency, recommendations, and explanation
- `POST /api/v1/triage/batch` — Batch triage for up to 50 issues with per-item error isolation
- `GET /api/v1/model/info` — Sanitized model architecture, TF-IDF parameters, and test metrics
- `POST /predict` — Legacy v1.0 compatibility endpoint

### GitHub Repository Integration
- `POST /api/v1/github/validate` & `/repository` — Validates GitHub URLs/slugs and fetches repository metadata
- `POST /api/v1/github/issues` — Fetches authentic repository issues (excluding pull requests)
- `POST /api/v1/github/triage` — Fetches repository issues and runs end-to-end ML triage with aggregated distributions

### Advanced Analytics & Reports
- `POST /api/v1/analytics/report` — Generates full `RepositoryIntelligenceReport` (health score, trends, risks, similar issues, recommendations, executive summary)
- `POST /api/v1/analytics/health-score` — Computes explainable 0–100 Repository Health Score
- `POST /api/v1/analytics/risks` — Surfaces backlog bottlenecks and risk items
- `POST /api/v1/analytics/similar` — Discovers related issues / potential duplicates via TF-IDF cosine similarity
- `POST /api/v1/analytics/export` — Exports filtered analytics in structured `csv` or `json` format

---

## 📊 Repository Health Score & Intelligence Methodology

- **Health Score (0–100):** Starts at `100` with transparent deductions for unresolved P0 blockers (`-12` each, max `-36`), P1 regressions (`-5` each, max `-20`), 60+ day stale issues (`-3` each, max `-15`), >25%/50% unlabelled issues (`-8`/`-15`), and >25% empty descriptions (`-10`), plus a resolution velocity bonus (`+8` when >=50% closed on samples >=5). Samples under 3 issues are flagged `is_confident: false`.
- **Related Issue Discovery:** Computes TF-IDF unigram cosine similarity across weighted issue titles and bodies without self-comparison, surfacing `Related Issue` (>=0.30) and `Potential Duplicate` (>=0.50) suggestions strictly for human review.
- **ML Benchmark (Held-Out Split):** Complement Naive Bayes achieved **90.0% Accuracy**, **0.7333 Macro F1**, and **0.8533 Weighted F1** (vs 80.0% Accuracy / 0.4688 Macro F1 for Logistic Regression and Linear SVM).

---

## ☁️ Deployment Guide

1. **Docker Compose (VPS / VM / Local Server):** Run `docker compose up -d --build` behind a TLS reverse proxy (Nginx, Caddy, or Traefik). Set `CORS_ORIGINS` to your public domain and pass `GITHUB_TOKEN` via environment secrets.
2. **Managed PaaS (Render / Railway / Fly.io):** Deploy `Dockerfile.api` as a web service on port `8000` with health check path `/health/ready`, and deploy `Dockerfile.dashboard` (or Streamlit Community Cloud pointing to `app/streamlit_app.py`) with `TRIAGE_API_URL` set to the deployed API URL.
3. **Note on Live Cloud Verification:** Deployment manifests and Dockerfiles are configured and ready; verify `/health/ready` and end-to-end UI connectivity in your target hosting environment after provisioning.

---

## 🧪 Testing & Verification

Run the complete **97-test** automated verification suite (zero internet or GitHub credentials required):

```powershell
python -m unittest discover tests -v
```

| Test Module | Coverage | Count |
| :--- | :--- | :---: |
| `tests/test_foundation.py` | Backups, settings, file I/O, logging, legacy file preservation | 7 |
| `tests/test_data_pipeline.py` | Label parsing, normalization, text cleaning, corpus generation | 9 |
| `tests/test_modeling.py` | TF-IDF leakage prevention, training, comparison, edge cases | 6 |
| `tests/test_triage_engine.py` | Priority heuristics, negation handling, blast radius, urgency | 9 |
| `tests/test_api.py` | FastAPI validation, CORS, batch triage, legacy `/predict` | 13 |
| `tests/test_dashboard_client.py` | API client resilience, session deduplication, Altair charts | 6 |
| `tests/test_github_integration.py` | URL/SSRF validation, PR filtering, rate limits, GitHub routes | 16 |
| `tests/test_analytics_intelligence.py` | Metrics, trends, health score, risks, similarity, exports | 16 |
| `tests/test_production_readiness.py` | CORS rules, secret redaction, rate limiter, probes, Docker/CI checks | 15 |
| **Total** | | **97** |

---

## 🔒 Security Notes

- **Secret Redaction:** `SensitiveDataFilter` automatically strips GitHub PATs (`ghp_*`, `github_pat_*`) and `Authorization` tokens from logs before output.
- **SSRF Prevention:** `parse_github_repo_url` strictly limits outbound GitHub requests to `github.com`, `www.github.com`, and `api.github.com`.
- **Non-Root Containers:** Both Docker images run as unprivileged `appuser` and exclude `.env*`, `backup/`, and legacy credential scripts via `.dockerignore`.
- **Sanitized Error Responses:** HTTP 500 handlers log details internally and return generic JSON error payloads to clients without stack traces or filesystem paths.

---

## 🖼️ Dashboard Views & Screenshots

> Run both servers locally (`uvicorn` on `:8000` and `streamlit` on `:8501`) and open `http://localhost:8501` to view each section:
1. **Dashboard Overview:** Backend connectivity status pill, session metrics, and recent triage ledger.
2. **Issue Analyzer:** Curated real-world issue presets, confidence gauge, priority SLA badge, and maintainer action checklist.
3. **GitHub Repo Triage:** Live repository validation card, state/count filters, category/priority charts, and searchable issue explorer.
4. **Repository Intelligence & Analytics:** 0–100 Health Score card, AI Executive Briefing, time-series trajectory line chart, backlog risk accordions, duplicate cards, and CSV/JSON download buttons.
5. **Model Information & Settings:** Live model hyperparameters, benchmark table, API URL config, and diagnostic ping test.

---

## ⚠️ Known Limitations

- The supervised ML classifier was trained on a compact multi-repository corpus (48 issues); rare categories benefit from periodic retraining as more labelled data is collected.
- Priority (`P0–P4`), severity, urgency, and Repository Health Scores are transparent rule-based heuristics (`is_heuristic: true`), not ML ground-truth classifiers.
- In-memory rate limiting and GitHub TTL caching are process-local (`WORKERS=1`); multi-worker horizontal scaling should swap in Redis-backed stores.

---

## 📜 License

This project is licensed under the MIT License.
