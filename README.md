# GitHub Issue Triage ML

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-66%2F66%20Passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)]()

An enterprise-ready, production-grade AI platform that automatically classifies and prioritizes GitHub issues using Natural Language Processing (NLP) and Machine Learning. 

Designed for open-source maintainers and engineering teams, the platform eliminates manual issue triaging overhead by analyzing issue titles and descriptions, predicting issue categories with high accuracy, calculating multidimensional priority and severity scores, and providing structured action recommendations.

---

## 🌟 Key Features

- **Empirically-Validated NLP Classification:** Uses TF-IDF n-gram feature extraction (unigrams + bigrams) with a **Complement Naive Bayes** classifier tailored specifically to handle imbalanced software engineering corpora.
- **Multidimensional Priority Engine:** Transparent rule-based heuristic scoring (0–100) assigning priority tiers (`P0` to `P4`), SLA deadlines, blast-radius severity assessment, and operational urgency detection.
- **High-Performance FastAPI REST API:** Fully asynchronous REST backend featuring `/api/v1` routes, CORS middleware, lifespan model caching, typed Pydantic V2 schemas, and 100% backward compatibility with legacy endpoints (`/predict`).
- **Interactive Midnight Dashboard:** Streamlit web application with custom dark theme, preloaded open-source issue presets (Pandas, VS Code, Django, Scikit-learn), real-time triage inspection, and Altair session analytics.
- **Real-Time GitHub Repository Connector:** Direct REST API integration with any public or private repository. Validates URLs, excludes pull requests, fetches authentic issues with state/label filters, and executes automated batch triage with live analytics.
- **Strict Methodological Honesty:** Strictly separates genuine ML classification (`Bug`, `Feature`, `Documentation`, `Question`) from heuristic priority scoring (`is_heuristic: true`). Zero fabricated labels or artificial metrics.
- **Comprehensive Test Suite:** 66 rigorous unit and integration tests covering data pipelines, NLP tokenization, model training, priority heuristics, REST API endpoints, GitHub API mocking, and dashboard client state.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Client["Presentation & Client Layer"]
        UI["Streamlit Dashboard (:8501)"]
        CLI["Maintainer / CI/CD CLI"]
        ExtAPI["External Systems / Webhooks"]
    end

    subgraph API["Backend API Layer (:8000)"]
        FastAPI["FastAPI Application (app/main.py)"]
        Router["API Routers (/api/v1/triage, /health, /model/info)"]
        ClientLib["TriageAPIClient (app/client.py)"]
    end

    subgraph CoreEngine["Intelligent Triage Engine (src/triage_ml)"]
        Predictor["IssuePredictor\n(TF-IDF + ComplementNB)"]
        Scorer["PriorityScorer\n(0-100 Heuristics, Negation-Aware)"]
        Severity["SeverityAnalyzer\n(5D Blast Radius)"]
        Urgency["UrgencyDetector\n(Operational Deadlines)"]
        Recommender["RecommendationEngine\n(Maintainer Next Steps)"]
    end

    subgraph DataArtifacts["Artifacts & Storage"]
        ModelPickle["models/issue_type_classifier.joblib"]
        ModelMeta["models/metadata.json"]
        DataProc["data/processed/"]
        SamplePresets["data/sample_issues.json"]
    end

    UI --> ClientLib
    ClientLib --> Router
    CLI --> Router
    ExtAPI --> Router
    Router --> FastAPI
    FastAPI --> CoreEngine

    CoreEngine --> Predictor
    CoreEngine --> Scorer
    CoreEngine --> Severity
    CoreEngine --> Urgency
    CoreEngine --> Recommender

    Predictor --> ModelPickle
    Router --> ModelMeta
    UI --> SamplePresets
```

---

## 📂 Repository Structure

```text
github-issue-triage-ml/
├── app/                             # FastAPI Backend & Streamlit Frontend
│   ├── main.py                      # FastAPI application entrypoint & factory
│   ├── schemas.py                   # Pydantic request/response schemas
│   ├── dependencies.py              # Singleton dependency injection
│   ├── client.py                    # Resilient HTTP API client for dashboard
│   ├── state.py                     # Streamlit session state management
│   ├── streamlit_app.py             # Streamlit application entrypoint
│   ├── routes/                      # REST API endpoints
│   │   ├── health.py                # Health & diagnostic checks
│   │   ├── model_info.py            # Model architecture and metrics inspection
│   │   ├── triage.py                # Single & batch issue triage endpoints
│   │   └── github.py                # GitHub repository validation & live triage
│   ├── ui/                          # Custom UI design system
│   │   ├── theme.py                 # Midnight theme CSS styling
│   │   ├── components.py            # Badges, status pills & result cards
│   │   └── charts.py                # Altair dark-mode chart renderers
│   └── pages_ui/                    # Dashboard page views
│       ├── overview.py              # Platform overview & recent activity
│       ├── analyzer.py              # Single issue analysis & presets
│       ├── github_repo.py           # Real-time GitHub repository analysis
│       ├── analytics.py             # Session distribution & ledger
│       ├── model_info.py            # Model metrics, hyperparameters & vocabulary
│       └── settings_page.py         # API connection configuration
├── backup/original_repo/            # Verified pristine backups of original repository
├── config/                          # Centralized configuration
│   └── settings.py                  # Project settings, thresholds, SLAs, and taxonomy
├── data/                            # Datasets and benchmarks
│   ├── issues_raw.csv               # Original raw issue dataset
│   ├── issues_clean.csv             # Original cleaned issue dataset
│   ├── labels.csv                   # Original label file
│   ├── sample_issues.json           # 22 authentic open-source sample issues
│   └── processed/                   # Preprocessed multi-repo benchmark datasets
├── models/                          # Serialized ML artifacts
│   ├── issue_type_classifier.joblib # Production Complement Naive Bayes pipeline
│   └── metadata.json                # Benchmark metrics, parameters & evaluation log
├── scripts/                         # Command-line workflows
│   ├── fetch_issues.py              # Original GitHub API issue collector
│   ├── preprocess.py                # Original text cleaner
│   ├── train_model.py               # Original trainer
│   └── train_pipeline.py            # Modern reproducible ML training runner
├── src/triage_ml/                   # Modular Python core library
│   ├── data/                        # Dataset loaders, label normalizers & clients
│   ├── nlp/                         # Text cleaning & TF-IDF vectorization
│   ├── models/                      # Classifier factory, trainer, evaluator, predictor
│   ├── prioritization/              # Priority scorer, severity, urgency & recommendations
│   └── utils/                       # File I/O and logging utilities
├── tests/                           # Complete 66-test automated test suite
│   ├── test_foundation.py           # Phase 1: Architecture & integrity tests
│   ├── test_data_pipeline.py        # Phase 2: Label normalization & NLP preprocessing
│   ├── test_modeling.py             # Phase 3: Classifier benchmarking & inference
│   ├── test_triage_engine.py        # Phase 4: Prioritization heuristics & engine
│   ├── test_api.py                  # Phase 5: FastAPI REST endpoints
│   ├── test_dashboard_client.py     # Phase 6: Streamlit client, state & charts
│   └── test_github_integration.py   # Phase 7: GitHub client, SSRF checks, pagination & API
├── requirements.txt                 # Pinned project dependencies
├── setup.py                         # Installable package setup
└── README.md                        # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Installation

Clone the repository and install the dependencies in a Python 3.10+ environment:

```bash
git clone https://github.com/sanchalitorpe13/github-issue-triage-ml.git
cd github-issue-triage-ml

# Create and activate a virtual environment
python -m venv venv

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### 2. Start the FastAPI Backend

Run the production FastAPI server using Uvicorn on port `8000`:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- API Base URL: `http://127.0.0.1:8000`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc Documentation: `http://127.0.0.1:8000/redoc`

### 3. Launch the Streamlit Dashboard

In a separate terminal (with virtual environment active), launch the dashboard on port `8501`:

```bash
streamlit run app/streamlit_app.py --server.port 8501
```

- Dashboard Web UI: `http://localhost:8501`

---

## 🔌 API Reference & Usage

### 1. Health & Readiness Probe
```http
GET /api/v1/health
```
```bash
curl -X GET http://127.0.0.1:8000/api/v1/health
```
**Response (200 OK):**
```json
{
  "status": "healthy",
  "version": "2.0.0",
  "model_loaded": true,
  "triage_engine_status": "operational",
  "supported_classes": ["Bug", "Documentation", "Feature", "Question"]
}
```

---

### 2. Single Issue Triage
```http
POST /api/v1/triage
```
```bash
curl -X POST http://127.0.0.1:8000/api/v1/triage \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Fatal SIGSEGV crash when worker thread terminates abnormally",
    "body": "When worker receives SIGTERM during database connection pool drain, memory corruption causes crash with exit code 139. Production affected."
  }'
```

**Response (200 OK):**
```json
{
  "issue_id": null,
  "title": "Fatal SIGSEGV crash when worker thread terminates abnormally",
  "predicted_category": "Bug",
  "confidence": 0.884,
  "category_probabilities": {
    "Bug": 0.884,
    "Feature": 0.052,
    "Documentation": 0.038,
    "Question": 0.026
  },
  "priority": {
    "level": "P0",
    "score": 95,
    "is_heuristic": true,
    "method": "rule_based",
    "sla_hours": 4,
    "factors": {
      "base_category_weight": 40,
      "severity_score": 35,
      "urgency_score": 20,
      "keyword_boost": 0
    }
  },
  "severity": {
    "level": "Critical",
    "factors": ["Crash / Process abort", "Production outage / Severe impact"]
  },
  "urgency": {
    "level": "High",
    "deadline_detected": false
  },
  "recommendations": [
    "🚨 Immediate triage required: assign senior on-call engineer within 4 hours.",
    "Reproduce crash with memory sanitizer / valgrind in isolated container.",
    "Verify if connection pool termination sequence handles unhandled exceptions."
  ],
  "explanation": {
    "category_reasoning": "Classified as 'Bug' with 88.4% model confidence.",
    "priority_reasoning": "Assigned P0 (Score: 95/100, SLA: 4h) due to critical crash indicators and production outage risk."
  }
}
```

---

### 3. Batch Issue Triage
```http
POST /api/v1/triage/batch
```
Submit up to 100 issues simultaneously for high-throughput automated triage. Returns individual triage results and aggregated statistics (category and priority distribution, average confidence).

---

### 4. GitHub Repository Validation
```http
POST /api/v1/github/validate
```
```bash
curl -X POST http://127.0.0.1:8000/api/v1/github/validate \
  -H "Content-Type: application/json" \
  -d '{"repo_url": "https://github.com/pallets/flask"}'
```
Validates repository URL format (enforcing strict SSRF host controls) and returns repository metadata (stars, forks, open issues count, default branch).

---

### 5. GitHub Live Repository Triage
```http
POST /api/v1/github/triage
```
```bash
curl -X POST http://127.0.0.1:8000/api/v1/github/triage \
  -H "Content-Type: application/json" \
  -d '{
    "repo_url": "https://github.com/pallets/flask",
    "state": "open",
    "max_issues": 25
  }'
```
Fetches authentic issues directly from GitHub, excludes pull requests, normalizes payloads, and runs the entire ML classification and priority scoring pipeline across all fetched issues. Returns aggregated category/priority distributions and individual triage assessments.

---

### 6. Legacy Endpoint Compatibility
```http
POST /predict
```
Preserves exact backward compatibility with the original version 1.0 endpoint:
```json
{
  "title": "Error while building documentation",
  "body": "Sphinx build fails with missing module docutils"
}
```
**Response (200 OK):**
```json
{
  "predicted_labels": ["Documentation"]
}
```

---

## 📊 Machine Learning Model Details

### Model Selection & Benchmark
Three candidate architectures were trained and benchmarked on held-out test splits:

| Model Architecture | Accuracy | Macro F1 | Weighted F1 | Minority Class Performance |
| :--- | :---: | :---: | :---: | :---: |
| **Complement Naive Bayes (Selected)** | **90.0%** | **0.7333** | **0.8533** | **1.00 F1 on `Feature` & `Question`** |
| Multinomial Logistic Regression | 80.0% | 0.4688 | 0.7425 | Underperformed on minority classes |
| Calibrated Linear SVM | 80.0% | 0.4688 | 0.7425 | Underperformed on minority classes |

### Feature Engineering
- **Preprocessor:** Preserves markdown code fences (`[CODE_BLOCK]`), tracebacks (`[TRACEBACK]`), strips extraneous punctuation, and normalizes whitespaces.
- **Vectorizer:** Unigram + Bigram TF-IDF (`ngram_range=(1, 2)`), sublinear TF scaling (`sublinear_tf=True`), fitted strictly on the training split to guarantee zero data leakage.

### Reproduce Training Pipeline
To retrain and re-benchmark all baseline models from scratch:
```bash
python scripts/train_pipeline.py
```

---

## 🖥️ Streamlit Dashboard Walkthrough

The web dashboard is organized into 6 dedicated views:

1. **🏛️ System Overview:** Real-time backend status, model configuration, priority SLA reference table, and recent triage ledger.
2. **🔍 Issue Analyzer:**
   - Pre-loaded sample selector with authentic issues from **Pandas**, **VS Code**, **Django**, and **Scikit-learn**.
   - Interactive title and description inputs.
   - Live triage execution displaying prediction confidence gauges, category pills, priority badges, SLA countdowns, and maintenance action checklists.
3. **🐙 GitHub Repo Triage:**
   - Validates any public or private GitHub repository URL or slug with live metadata preview.
   - Fetches authentic open or closed issues with pull request exclusion and configurable counts.
   - Runs full ML category classification, priority heuristics, and severity scoring across all issues.
   - Provides an interactive search table with multi-factor filters (Category, Priority, State) and deep-dive issue inspection cards with clickable GitHub links.
4. **📈 Session Analytics:**
   - Real-time Altair donut chart of category distribution.
   - Priority tier breakdown bar chart (`P0` through `P4`).
   - Confidence score histogram and full session ledger table.
5. **🧠 Model Architecture & Metrics:** Complete transparency view showing active model parameters, TF-IDF vectorizer configuration, evaluation metrics, and canonical class taxonomy.
6. **⚙️ Settings:** Live FastAPI server connection status, URL configuration, and session history management.

---

## 🧪 Testing & Validation

Run the complete 66-test validation suite:

```bash
python -m unittest discover tests -v
```

### Test Coverage Highlights:
- **`tests/test_foundation.py` (7 tests):** Integrity of backups, settings, file I/O, logging, and original file preservation.
- **`tests/test_data_pipeline.py` (9 tests):** Label normalization, stringified list regression fixes, text cleaning, and corpus generators.
- **`tests/test_modeling.py` (6 tests):** TF-IDF feature extraction, classifier training, evaluation metrics calculation, and inference edge-cases.
- **`tests/test_triage_engine.py` (9 tests):** Priority heuristic scoring, negation handling, workaround dampening, blast radius severity, and urgency detection.
- **`tests/test_api.py` (13 tests):** FastAPI route validation, request validation, error responses, CORS headers, batch processing, and legacy `/predict` compatibility.
- **`tests/test_dashboard_client.py` (6 tests):** API client request dispatching, error handling, session state deduplication, and Altair chart generators.
- **`tests/test_github_integration.py` (16 tests):** GitHub URL parsing & SSRF validation, rate limit handling, PR filtering, normalization, FastAPI `/github/*` routes, and triage execution.

---

## 🔒 Security & Best Practices

- **Zero Hardcoded Secrets:** Configuration uses `.env` with fallback defaults. API tokens and credentials are never stored in code, logs, or error responses.
- **SSRF Protection:** Strict hostname verification ensures only `github.com` and official API endpoints can be contacted, actively rejecting internal loopback, intranet, or external hosts.
- **Safe Serialization:** Replaced unsafe `pickle` in modern pipelines with `joblib` and atomic write file helpers.
- **Input Sanitization:** Robust regex-based cleaners prevent injection attacks and handle empty, non-English, or punctuation-only submissions gracefully.

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.
