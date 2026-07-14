<p align="center">
  <img src="https://img.shields.io/badge/status-active-success" alt="Status" />
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python" />
  <img src="https://img.shields.io/badge/tests-942%20tests-brightgreen" alt="Tests" />
  <img src="https://img.shields.io/badge/models-XGBoost%20%7C%20LightGBM%20%7C%20NN-orange" alt="Models" />
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="License" />
</p>

# FIFA World Cup Predictor AI

An end-to-end machine learning system that predicts FIFA World Cup outcomes — from group stage qualification to the final scoreline — across past, present, and future tournaments. The system combines historical data for all 22 World Cups (1930–2022) with ensemble ML models, tournament simulation, and explainable AI to produce probability-driven forecasts.

**What it does:**
- Trains XGBoost, LightGBM, and neural network models on 856 historical matches
- Predicts match outcomes (home win / draw / away win) with confidence intervals
- Predicts exact scorelines via Poisson-modelled expected goals
- Simulates full tournaments (group stage + knockout bracket) for 2026 and 2030
- Predicts starting XIs, substitutions, extra time, and penalty shootouts
- Forecasts FIFA rankings, youth development, and the Football Future Index (FFI)
- Generates interactive dashboards and timelines with Chart.js

---

## Features

| Feature | Status | Description |
|---------|--------|-------------|
| **Match Outcome Prediction** | ✅ | Ensemble of XGBoost + LightGBM + Neural Network with 95% confidence intervals |
| **Scoreline Prediction** | ✅ | Poisson-based expected goals model predicting exact score distributions |
| **Tournament Simulation** | ✅ | Full 2026 (48-team) and 2030 tournament simulation with groups, knockouts, ET, penalties |
| **2022 World Cup Replay** | ✅ | Re-simulates 2022 World Cup and compares predicted vs. real results |
| **Starting XI Prediction** | ✅ | XGBoost trained on historical lineups with position-constrained selection |
| **Substitution Prediction** | ✅ | XGBoost regression for substitution timing and tactical reasoning |
| **Extra Time Prediction** | ✅ | XGBoost classifier for ET probability + Monte Carlo penalty shootouts |
| **Penalty Shootout Simulation** | ✅ | Keeper/taker skill estimation with full probability tree + Monte Carlo |
| **Injury Risk Model** | ✅ | XGBoost models for player availability and reinjury probability |
| **FIFA Rankings Forecasting** | ✅ | Elo-based rankings with 10-year factor model (youngsters, manager, aging, talent pipeline) |
| **Football Future Index (FFI)** | ✅ | Composite index across 6 dimensions (talent, manager, financial, league, squad age, youth) |
| **Youth Pipeline Projection** | ✅ | Evaluates U17/U20/young senior cohorts and projects squad strength 4–8 years ahead |
| **Player Development Curves** | ✅ | Position-specific age curves with Monte Carlo simulation for 10-year projections |
| **Awards Prediction** | ✅ | Golden Boot, Golden Ball, Golden Glove, Best Young Player, Most Assists with probability distributions |
| **Venue Influence Analysis** | ✅ | Continent advantage, temperature, humidity, travel fatigue, altitude, stadium size composite score |
| **Feature Engineering** | ✅ | 14 player features per tournament (age, form, xG, market value, injury history, fatigue, etc.) |
| **Explainable AI** | ✅ | SHAP values, feature importance, confidence intervals for all 9 model types |
| **Interactive Dashboard** | ✅ | Self-contained HTML dashboard (Chart.js + Tailwind) with 5 sections, 12+ chart types |
| **Tournament Timeline** | ✅ | Interactive HTML timeline for 2026 World Cup |
| **Data Validation** | ✅ | Tournament integrity checks, row counts, summary statistics across all 22 tournaments |
| **ETL Pipeline** | ✅ | 5-source extract/transform/load pipeline with synthetic data connectors |
| **Database Schema** | ✅ | PostgreSQL schema with 27 tables, foreign keys, indexes, and seed data |
| **Testing Suite** | ✅ | 942+ tests across 27 test files covering every module |

---

## Quick Start

```bash
# Clone the repository
# Clone the repository
git clone https://github.com/Nik-coder-10/fifa_wc_predictor/tree/main
cd fifa-world-cup-predictor-ai

# Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Generate training datasets
python -m worldcup.training

# Run the 2026 World Cup simulation
python -m worldcup.simulator

# Generate the interactive dashboard
python generate_dashboard.py

# Open dashboard.html in your browser
start dashboard.html
cd fifa-world-cup-predictor-ai

# Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Generate training datasets
python -m worldcup.training

# Run the 2026 World Cup simulation
python -m worldcup.simulator

# Generate the interactive dashboard
python generate_dashboard.py

# Open dashboard.html in your browser
start dashboard.html
```

That's the fastest path from zero to a simulated World Cup with a live dashboard. From here, explore the [Installation](#installation) section for the full pipeline or [Running Tests](#running-tests) to verify everything works.

---

## Tech Stack

### Machine Learning
| Library | Purpose |
|---------|---------|
| XGBoost | Match outcome, scoreline, starting XI, substitution, ET, injury models |
| LightGBM | Ensemble match outcome classifier |
| scikit-learn | Neural network (MLPClassifier), metrics, preprocessing |
| SHAP | Model interpretability and feature importance |
| NumPy / Pandas | Data manipulation, feature engineering, statistical modelling |
| joblib | Model serialization |

### Backend & Infrastructure
| Component | Technology |
|-----------|-----------|
| Prediction engine | Python CLI modules (`worldcup/` package) |
| ETL pipeline | Python (`etl/` package with source connectors) |
| Database | PostgreSQL 15 schema (27 tables, 3 migration files) |
| Dashboard | HTML + Chart.js v4 + Tailwind CSS (self-contained, no server needed) |

### Testing
| Tool | Purpose |
|------|---------|
| pytest | Test runner with custom markers (unit, integration, ml, simulation, slow) |
| pytest-cov | Code coverage reporting |
| FastAPI TestClient | API endpoint testing (optional, requires FastAPI microservices) |

---

## System Architecture

```mermaid
graph TB
    subgraph Data["Data Layer"]
        CSV[CSV Files<br/>data/worldcup/]
        DB[(PostgreSQL Schema<br/>27 tables)]
        ETL[ETL Pipeline<br/>extract → transform → load]
    end

    subgraph Models["Prediction Models"]
        EN[Ensemble<br/>XGBoost+LGBM+NN]
        SC[Scoreline<br/>Poisson xG]
        XI[Starting XI<br/>XGBoost]
        SUB[Substitution<br/>XGBoost]
        ET[Extra Time<br/>XGBoost]
        PEN[Penalty<br/>Monte Carlo]
        INJ[Injury<br/>XGBoost]
    end

    subgraph Analytics["Analytics & Forecasting"]
        RK[Rankings<br/>Elo + Factor Model]
        FFI[Football Future Index<br/>6 Dimensions]
        YP[Youth Pipeline<br/>Cohort Evaluation]
        DV[Development<br/>Age Curves]
    end

    subgraph Simulation["Tournament Simulation"]
        SIM[Simulator<br/>2026 / 2030]
        REP[2022 Replay<br/>Pred vs Real]
        AW[Awards<br/>Golden Boot/Ball/Glove]
        TL[Timeline<br/>HTML Generator]
    end

    subgraph Explainability["Explainable AI"]
        SHAP[SHAP Values]
        FI[Feature Importance]
        CI[Confidence Intervals]
        UV[Uncertainty Estimates]
    end

    subgraph Output["Outputs"]
        RPT[Reports<br/>33 JSON files]
        DSH[Dashboard<br/>dashboard.html]
        TIM[Timeline<br/>timeline_2026.html]
        CSVO[CSV Exports<br/>Simulation Data]
    end

    CSV --> ETL
    ETL --> DB
    CSV --> Models
    CSV --> Analytics
    Models --> Simulation
    Analytics --> Simulation
    Simulation --> Output
    Models --> Explainability
    Analytics --> Explainability
    Explainability --> Output
```

---

## Machine Learning Pipeline

### Data Collection
Historical World Cup data covers all 22 tournaments (1930–2022) with 856 matches. The data is generated synthetically via `worldcup/builder.py` based on real metadata (tournament structures, team strengths, player names). An ETL pipeline in `etl/` provides connectors for real data sources:

| Source | Connector | Data |
|--------|-----------|------|
| FIFA (synthetic) | `etl/sources/fifa.py` | Ranking data |
| FBref (synthetic) | `etl/sources/fbref.py` | Match statistics |
| Transfermarkt (synthetic) | `etl/sources/transfermarkt.py` | Player/club data |
| Understat (synthetic) | `etl/sources/understat.py` | Expected stats (xG, xA) |
| UEFA (synthetic) | `etl/sources/uefa.py` | Coefficient data |

> **Note:** The ETL sources use synthetic data by default. To connect to real APIs, implement the fetch logic in the respective source module. Usage must comply with each provider's terms of service.

### Data Preprocessing
- **Validation:** `worldcup/validate.py` runs tournament integrity checks (match counts per stage, group sizes, knockout progression) and computes summary statistics.
- **Feature Engineering:** `worldcup/features.py` engineers 14 player-level features per tournament (age, minutes, goals, assists, xG, xA, market value, injury history, contract duration, club form, international form, fatigue, disciplinary record, leadership score).
- **Venue Features:** `worldcup/venue.py` computes per-match venue attributes: home continent advantage, temperature deviation, humidity, travel fatigue (Haversine distance), altitude impact, stadium size, crowd capacity — combined into a composite venue influence score.

### Feature Engineering
Each match gets a feature vector combining:
- **Strength difference** (team strength delta)
- **Home/away team strengths** (from `metadata.TEAM_STRENGTHS`)
- **Knockout stage indicator**
- **Year normalization** (1930→0, 2022→1)
- **Player form** (avg rating, goal contributions per team from ratings)
- **Venue influence** (continent advantage, travel fatigue, altitude, stadium)
- **Tactical features** (formation one-hot encoding for home and away)
- **Injury impact** (missing player strength from injury features)
- **Historical head-to-head** (win/draw/loss counts in prior meetings)
- **Recent team form** (rolling average of goals scored/conceded)

### Model Training
Nine distinct ML models are trained:

| Model | Algorithm | Target | Features |
|-------|-----------|--------|----------|
| **Ensemble** | XGBoost + LightGBM + MLP | H/W/D outcome | 25+ match-level features |
| **Scoreline** | XGBoost Regressor (×2) | Home xG, Away xG | 41 match-level features |
| **Starting XI** | XGBoost Classifier | Player starts (0/1) | Per-player-per-match features |
| **Substitution** | XGBoost Regressor | Sub minute (45–95) | Match state features |
| **Extra Time** | XGBoost Classifier | ET occurs (0/1) | KO match features |
| **Injury** | XGBoost (×2) | Availability, Reinjury | 14+ player features |
| **Player Development** | Age-curve fit + Monte Carlo | Rating, minutes, market value | Position-specific curves |

Training uses `leave-one-tournament-out` cross-validation: for each of the 22 tournaments, models are trained on all other tournaments and evaluated on the held-out one.

### Prediction Pipeline
Predictions are generated by:
1. Loading the relevant model (trained and cached via `joblib`)
2. Building the feature vector for the match/player in question
3. Running inference to produce probabilities or expected values
4. Computing confidence intervals via bootstrapping (ensemble) or Poisson variance (scoreline)
5. Formatting results into structured JSON reports in `reports/`

### Simulation Engine
The tournament simulator (`worldcup/simulator.py`) runs a full 2026 or 2030 World Cup:
1. **Group Stage:** 48 teams → 12 groups of 4 → top 2 + 8 best third-placed advance
2. **Round of 32 → Round of 16 → Quarter-finals → Semi-finals → Final + Third Place**
3. Each match simulated using the prediction engine with:
   - Score generation (Poisson-based)
   - Starting XI selection
   - Substitution timing
   - Card events
   - Extra time (if knockout match is drawn)
   - Penalty shootout (if still tied after ET)
4. Full results exported as CSV to `data/worldcup/{year}/`

The 2022 replay (`worldcup/replay2022.py`) applies the same logic against the actual 2022 teams and compares simulated results with real outcomes.

---

## Prediction Methodology

All predictions are expressed as **probabilities** with associated **confidence intervals**. The system does not claim deterministic accuracy.

### How predictions are made

| Factor | Used In | Method |
|--------|---------|--------|
| **Team strength** | All models | 0–100 strength rating per nation from `metadata.py`, updated by Elo in rankings |
| **Historical performance** | Ensemble, Scoreline | Head-to-head win/draw/loss counts across all prior World Cup meetings |
| **Player form** | Scoreline, Starting XI | Average player ratings + goal contributions per match from ratings data |
| **Venue effects** | Scoreline, Starting XI, ET | Continent advantage, temperature, humidity, travel fatigue, altitude composite score |
| **Tactics** | Scoreline | Formation one-hot encoding (4-3-3, 4-4-2, 3-5-2, 4-2-3-1, 5-3-2) |
| **Injury information** | Scoreline, Starting XI | Missing player strength from injury features data |
| **Fatigue** | Starting XI, Substitution | Fixture congestion, minutes played, travel distance |
| **Knockout pressure** | Extra Time, Penalty | Stage normalization (final > semi > quarter > R16) |
| **Youth pipeline** | Rankings, FFI | U17/U20/young senior cohort quality from youth pipeline |
| **Manager quality** | Rankings, FFI | Heuristic manager quality per nation |
| **Squad age profile** | Rankings, FFI | Average age and age distribution of the squad |
| **Financial strength** | FFI | Market values from player features |
| **League development** | FFI | Strength of domestic league infrastructure |

---

## Data Sources

The project is designed to work with data from:

| Provider | Type | Connector |
|----------|------|-----------|
| **FIFA** | World Cup match data, rankings | `etl/sources/fifa.py` |
| **FBref** | Match statistics, player data | `etl/sources/fbref.py` |
| **Transfermarkt** | Player/club data, market values | `etl/sources/transfermarkt.py` |
| **Understat** | Expected goals/assists | `etl/sources/understat.py` |
| **UEFA** | Coefficient data | `etl/sources/uefa.py` |

> **Important:** The included synthetic data is for development and testing only. Usage of data from any provider must comply with their respective licensing and terms of service. This project does not redistribute proprietary datasets. To use real data, implement the fetch logic in the appropriate source module and run `python run_etl.py`.

---

## Installation

### Prerequisites
- Python 3.10+
- pip

### Local Setup

```bash
# Clone the repository
git clone https://github.com/your-org/fifa-world-cup-predictor-ai.git
cd fifa-world-cup-predictor-ai

# Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

The project data is pre-generated and included in the repository. To regenerate:

```bash
# Generate the full historical dataset (all 22 tournaments)
python -m worldcup.builder

# Alternatively, run the ETL pipeline
python run_etl.py
```

### Run the Full Pipeline

```bash
# 1. Generate training datasets
python -m worldcup.training

# 2. Engineer player features
python -m worldcup.features

# 3. Compute venue features
python -m worldcup.venue

# 4. Train ensemble model + backtest
python -m worldcup.ensemble

# 5. Train scoreline model + evaluate
python -m worldcup.scoreline

# 6. Compute rankings and future projections
python -m worldcup.rankings

# 7. Compute Football Future Index
python -m worldcup.ffi

# 8. Generate player development report
python -m worldcup.development

# 9. Run injury model
python -m worldcup.injury

# 10. Run starting XI prediction
python -m worldcup.startxi

# 11. Run substitution prediction
python -m worldcup.substitution

# 12. Simulate extra time and penalties
python -m worldcup.extratime
python -m worldcup.penalty

# 13. Simulate 2022 replay
python -m worldcup.replay2022

# 14. Simulate 2026 World Cup
python -m worldcup.simulator

# 15. Predict awards
python -m worldcup.awards

# 16. Run explanations
python run_explain.py

# 17. Generate validation report
python -m worldcup.validate

# 18. Generate interactive dashboard
python generate_dashboard.py
```

### Quick Start (Run All)

```bash
# From the project root:
python -m worldcup.training
python -m worldcup.features
python -m worldcup.venue
python -m worldcup.injury
python -m worldcup.ensemble
python -m worldcup.scoreline
python -m worldcup.rankings
python -m worldcup.ffi
python -m worldcup.development
python -m worldcup.startxi
python -m worldcup.substitution
python -m worldcup.extratime
python -m worldcup.penalty
python -m worldcup.replay2022
python -m worldcup.simulator
python -m worldcup.awards
python -m worldcup.validate
python run_explain.py
python generate_dashboard.py
```

### Database Setup (Optional)

The PostgreSQL schema is provided for production deployments:

```bash
# Create the database
createdb worldcup

# Run migrations
psql -d worldcup -f database/migrations/01_schema.sql
psql -d worldcup -f database/migrations/02_etl_tables.sql
psql -d worldcup -f database/migrations/03_worldcup_data.sql

# Seed data
psql -d worldcup -f database/seeds/seed_data.sql

# Verify
psql -d worldcup -f database/verify.sql
```

---

## Environment Variables

<details>
<summary><code>.env.example</code> — click to expand</summary>

```bash
# ── Database ──
# PostgreSQL connection string for the ETL load layer
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/worldcup

# ── ETL Source Connectors ──
# Base URLs for data source scraping (optional, default to public endpoints)
FIFA_BASE_URL=https://www.fifa.com/fifaplus/en/tournaments
FBREF_BASE_URL=https://fbref.com/en/
TRANSFERMARKT_BASE_URL=https://www.transfermarkt.com/
UNDERSTAT_BASE_URL=https://understat.com/
UEFA_BASE_URL=https://www.uefa.com/

# ── ETL Fetch Delay (seconds) ──
# Throttle between requests to rate-limited sources
ETL_REQUEST_DELAY=1.0

# ── Output Paths ──
# Root output directory for reports (default: ./reports)
REPORTS_DIR=./reports
# Root data directory (default: ./data/worldcup)
DATA_DIR=./data/worldcup

# ── ML Model Settings ──
# Random seed for reproducibility
RANDOM_SEED=42
# Number of bootstrap iterations for confidence intervals (ensemble)
N_BOOTSTRAP=100
# Number of Monte Carlo simulations (penalty, development)
N_SIMULATIONS=1000

# ── Tournament Simulation ──
# Default year for simulation
SIMULATION_YEAR=2026
# Number of groups (2026: 12 groups of 4)
GROUPS_COUNT=12
# Teams that advance per group (2026: top 2 + 8 best third-placed)
TEAMS_PER_GROUP=2
# Best third-placed teams advancing
BEST_THIRD_PLACED=8
```
</details>

---

## API Documentation

The project supports API testing via `tests/test_api.py`, which is designed to validate FastAPI microservice endpoints. The test file currently references microservice paths (`backend/app/main.py`, `prediction_engine/app/main.py`, etc.) that are **not yet implemented** as standalone services — the tests skip gracefully when the service files are not found.

### Planned API Endpoints

| Method | Route | Service | Description |
|--------|-------|---------|-------------|
| `GET` | `/health` | Backend API | Health check |
| `GET` | `/` | Backend API | Root endpoint |
| `GET` | `/health` | Prediction Engine | Health check |
| `POST` | `/predict` | Prediction Engine | Match outcome prediction (home, away, stage, year) |
| `GET` | `/health` | Simulation Engine | Health check |
| `POST` | `/simulate` | Simulation Engine | Tournament simulation (year) |
| `GET` | `/health` | Ranking Engine | Health check |
| `GET` | `/health` | Analytics Engine | Health check |
| `GET` | `/health` | Timeline Engine | Health check |

> **Note:** These endpoints are tested via `test_api.py` (9 tests) but require building FastAPI applications around the engine modules to become functional. Currently, all functionality is accessed via Python CLI commands.

---

## Project Structure

```
fifa-world-cup-predictor-ai/
├── .coveragerc                  # Coverage configuration
├── pytest.ini                   # Pytest markers and settings
├── run_etl.py                   # ETL pipeline entry point
├── run_explain.py               # Prediction explanations runner
├── generate_dashboard.py        # Dashboard HTML generator (829 lines)
├── dashboard.html               # Generated interactive dashboard (3.6 MB)
│
├── worldcup/                    # Core prediction engine (21 modules)
│   ├── __init__.py
│   ├── awards.py                # Golden Boot/Ball/Glove/BYP predictions
│   ├── builder.py               # Historical dataset builder (22 tournaments)
│   ├── development.py           # Player development age curves
│   ├── ensemble.py              # XGBoost+LGBM+NN ensemble
│   ├── explain.py               # SHAP explanations (1032 lines)
│   ├── extratime.py             # Extra time probability model
│   ├── features.py              # 14 player features engineering
│   ├── ffi.py                   # Football Future Index
│   ├── future.py                # Youth pipeline projection
│   ├── injury.py                # Injury risk model
│   ├── metadata.py              # Tournament metadata, strengths, codes
│   ├── penalty.py               # Penalty shootout simulation
│   ├── rankings.py              # Elo-based rankings + 10-year forecast
│   ├── replay2022.py            # 2022 World Cup replay
│   ├── scoreline.py             # Poisson expected goals model
│   ├── simulator.py             # 2026/2030 tournament simulator
│   ├── startxi.py               # Starting XI prediction
│   ├── substitution.py          # Substitution timing prediction
│   ├── training.py              # ML training dataset generators
│   ├── validate.py              # Data validation
│   └── venue.py                 # Venue influence scoring
│
├── etl/                         # ETL pipeline (5 modules)
│   ├── __init__.py
│   ├── extract.py               # Data extraction orchestrator
│   ├── transform.py             # Data transformation/normalization
│   ├── load.py                  # PostgreSQL loading
│   ├── validate.py              # Dataset validation
│   ├── report.py                # ETL report generation
│   ├── requirements.txt         # Python dependencies
│   ├── data/                    # Synthetic source data
│   │   ├── fifa_synthetic.csv
│   │   ├── fbref_synthetic.csv
│   │   ├── transfermarkt_synthetic.csv
│   │   ├── understat_synthetic.csv
│   │   ├── uefa_synthetic.csv
│   │   └── fifa_ranking_synthetic.csv
│   └── sources/                 # Source connectors
│       ├── __init__.py
│       ├── fifa.py
│       ├── fbref.py
│       ├── transfermarkt.py
│       ├── understat.py
│       └── uefa.py
│
├── database/                    # Database schema & migrations
│   ├── migrations/
│   │   ├── 01_schema.sql        # Core schema (15+ tables)
│   │   ├── 02_etl_tables.sql    # ETL pipeline tables
│   │   └── 03_worldcup_data.sql # World Cup detail tables
│   ├── seeds/
│   │   └── seed_data.sql        # Initial seed data
│   └── verify.sql               # Verification queries
│
├── data/worldcup/               # Core dataset (21 files, ~96K rows)
│   ├── matches.csv              # 856 matches across 22 tournaments
│   ├── ratings.csv              # 23,968 player ratings
│   ├── lineups.csv              # 18,832 lineup entries
│   ├── goals.csv                # 2,024 goals
│   ├── cards.csv                # 2,711 cards
│   ├── substitutions.csv        # 5,136 substitutions
│   ├── penalties.csv            # 516 penalties
│   ├── formations.csv           # 1,712 formation records
│   ├── match_details.csv        # 856 match details
│   ├── venue_features.csv       # 856 venue profiles
│   ├── player_features.csv      # 6,552 player-season records
│   ├── injury_events.csv        # 3,387 injury events
│   ├── injury_features.csv      # 6,552 injury profiles
│   ├── youth_pipeline.csv       # 5,139 youth records
│   ├── youth_scores.csv         # 76 national youth scores
│   ├── future_squad_strength.csv # 76 squad projections
│   ├── replacement_generation.csv # 76 replacement evaluations
│   ├── training_match_outcome.csv # 856 training records
│   ├── training_player_performance.csv # 23,968 training records
│   ├── training_tournament_summary.csv # 468 training records
│   ├── age_curves.json          # Position-specific age curves
│   └── 2026/                   # 2026 simulation CSVs
│   └── 2030/                   # 2030 simulation CSVs
│
├── reports/                     # Generated reports (33 files)
│   ├── predictions_2026.json    # 2026 match predictions (2.1 MB)
│   ├── predictions_final_2026.json # Final stage predictions
│   ├── rankings_2026.json       # Elo rankings & 10-year forecast
│   ├── rankings_2030.json       # 2030 rankings
│   ├── awards_2026.json         # Award predictions
│   ├── awards_2030.json         # 2030 award predictions
│   ├── ffi_2026.json            # Football Future Index
│   ├── ffi_2030.json            # 2030 FFI
│   ├── ensemble_backtest.json   # Backtest results
│   ├── scoreline_report.json    # Scoreline evaluation
│   ├── startxi_report.json      # Starting XI evaluation
│   ├── startxi_2026.json        # 2026 predicted XIs
│   ├── startxi_2030.json        # 2030 predicted XIs
│   ├── substitution_report.json # Substitution evaluation
│   ├── extratime_report.json    # Extra time evaluation
│   ├── extratime_2026.json      # 2026 ET predictions
│   ├── extratime_2030.json      # 2030 ET predictions
│   ├── penalty_report.json      # Penalty evaluation
│   ├── injury_report_*.json     # Injury risk report
│   ├── replay_2022_report.json  # 2022 replay results
│   ├── report_2030.json         # 2030 simulation results
│   ├── venue_report_*.json      # Venue analysis
│   ├── development_report_*.json # Development projections
│   ├── explain_2030.json        # SHAP explanations
│   ├── explain_ensemble_2030.json # Ensemble explanations
│   ├── feature_importance_*.json # Feature importance
│   ├── etl_report_*.json        # ETL pipeline report
│   ├── worldcup_validation_*.json # Validation report
│   └── timeline_2026.html       # Interactive timeline (1.3 MB)
│
└── tests/                       # Test suite (27 files, 942+ tests)
    ├── conftest.py              # Shared fixtures (synthetic data)
    ├── test_api.py              # API endpoint tests (9)
    ├── test_awards.py           # Awards tests (23)
    ├── test_builder.py          # Dataset builder tests (51)
    ├── test_database.py         # Database schema tests (16)
    ├── test_development.py      # Development curve tests (21)
    ├── test_ensemble.py         # Ensemble model tests (45)
    ├── test_etl.py              # ETL pipeline tests (13)
    ├── test_explain.py          # Explanation tests (68)
    ├── test_extratime.py        # Extra time tests (52)
    ├── test_features.py         # Feature engineering tests (26)
    ├── test_ffi.py              # FFI tests (25)
    ├── test_future.py           # Future projection tests (30)
    ├── test_injury.py           # Injury model tests (25)
    ├── test_integration.py      # Integration tests (26)
    ├── test_ml_pipeline.py      # ML pipeline tests (22)
    ├── test_penalty.py          # Penalty tests (48)
    ├── test_rankings.py         # Rankings tests (25)
    ├── test_replay2022.py       # Replay tests (19)
    ├── test_scoreline.py        # Scoreline tests (32)
    ├── test_simulation.py       # Simulation integration tests (31)
    ├── test_simulator.py        # Simulator unit tests (89)
    ├── test_startxi.py          # Starting XI tests (43)
    ├── test_substitution.py     # Substitution tests (48)
    ├── test_training.py         # Training dataset tests (22)
    ├── test_validate.py         # Validation tests (26)
    └── test_venue.py            # Venue tests (23)
```

---

## Running Tests

```bash
# Run all tests (may take 15+ minutes for ML training)
python -m pytest tests/ -q --tb=short

# Run fast tests only (skip ML training >60s)
python -m pytest tests/ -q -k "not slow" --tb=short

# Run specific test categories
python -m pytest tests/ -m unit       # Unit tests
python -m pytest tests/ -m integration # Integration tests
python -m pytest tests/ -m ml         # ML pipeline tests
python -m pytest tests/ -m simulation  # Simulation tests

# Run individual test files
python -m pytest tests/test_ensemble.py -q --tb=short
python -m pytest tests/test_scoreline.py -q --tb=short
python -m pytest tests/test_simulator.py -q --tb=short

# Run with coverage
python -m pytest --cov=worldcup --cov=etl --cov-report=term-missing tests/
```

### Custom Pytest Markers (defined in `pytest.ini`)

| Marker | Description |
|--------|-------------|
| `unit` | Unit tests (fast, no external deps) |
| `integration` | Integration tests (cross-module) |
| `ml` | ML model training tests |
| `simulation` | Tournament simulation tests |
| `api` | API endpoint tests |
| `database` | Database schema tests |
| `slow` | Tests that take >60 seconds |

---

## Performance Considerations

- **Model caching:** Trained models are not persisted to disk in the current version — each run retrains from scratch. This ensures reproducibility but increases runtime. Model serialization via `joblib` can be added for production use.
- **Bootstrap parallelism:** Ensemble confidence intervals use sequential bootstrap (100 iterations). This can be parallelized with `joblib.Parallel` for faster inference.
- **Monte Carlo simulations:** Penalty shootouts and player development projections use 1,000 iterations. This is configurable via environment variables.
- **Dataset size:** The core dataset has ~96K rows across 21 files. Feature engineering processes all data in-memory with Pandas/NumPy, which is efficient for this scale.
- **Leave-one-out CV:** Training 22 models (one per tournament) increases training time linearly. Each model is trained on ~815 matches and evaluated on ~41.
- **Slow tests:** Some ML training tests are marked `slow` and can take >60 seconds. Use `-k "not slow"` to skip them during development.

---

## Explainable AI

The project includes a comprehensive explainability module (`worldcup/explain.py`, 1,032 lines) that generates SHAP values, feature importance, and confidence intervals for all prediction models:

- **Ensemble explanations:** Feature importance per model (XGBoost, LightGBM, NN) + SHAP values for each match prediction, showing which factors drove the outcome
- **Scoreline explanations:** SHAP analysis for expected goals models, highlighting venue, form, and tactical contributions
- **Starting XI explanations:** Feature importance for player selection decisions
- **Substitution explanations:** Feature importance for substitution timing
- **Extra time explanations:** Feature importance for ET probability
- **Awards explanations:** Factor breakdown for Golden Boot/Ball/Glove predictions
- **Rankings explanations:** Decomposition of factor contributions (youngsters, manager, aging, talent pipeline)
- **FFI explanations:** Dimension-by-dimension breakdown of the composite index

Run explanations:
```bash
python run_explain.py
```

This generates:
- `reports/explain_2030.json` — full SHAP explanations for all models
- `reports/explain_ensemble_2030.json` — ensemble-specific explanations
- `reports/feature_importance_*.json` — global feature importance

---

## Screenshots

> *Screenshots to be added. The dashboard is a self-contained HTML file at `dashboard.html` (~3.6 MB) with 5 interactive sections: Country Statistics, Player Statistics, 2030 World Cup Simulations, Future Rankings & Projections, and Injury Projections. Open it directly in any modern browser — no server required.*

**Dashboard Preview:**
- **Country Statistics:** Bar chart of team strengths, radar chart of FFI dimensions, scatter plot of youth vs. senior score, top-20 ranked nations table
- **Player Statistics:** Rating distribution histogram, position-wise rating box plots, age-vs-rating scatter, market value by position, award probability breakdown
- **2030 Simulations:** Match probability matrix, extra time prediction table, group standings table, knockout bracket results
- **Future Rankings:** Squad strength projection bars, youth pipeline evaluation, replacement generation gap analysis, 10-year trend visualization
- **Injury Projections:** Injury type distribution (doughnut), position breakdown (bar), availability probability histogram, recovery days distribution

**Timeline Preview:**
- `reports/timeline_2026.html` (~1.3 MB) provides an interactive chronological view of the 2026 World Cup simulation.

---

## Future Roadmap

The following features are planned but not yet implemented:

- [ ] **FastAPI Microservices** — Package prediction engines as standalone FastAPI services with Docker
- [ ] **REST API Gateway** — Unified API for all prediction engines with authentication
- [ ] **React Frontend** — TypeScript React application with real-time predictions and visualizations
- [ ] **Real Data Integration** — Replace synthetic ETL sources with live scraping from FBref, Transfermarkt, Understat
- [ ] **Live Match Updates** — In-tournament prediction updates as matches are played
- [ ] **Historical Simulation Archive** — Re-simulate every past World Cup 1,000x for Monte Carlo distributions
- [ ] **Player Career Prediction** — Extend development curves to full career projections with transfer market estimates
- [ ] **Club vs. Country Form** — Factor in players' club form when making national team predictions
- [ ] **Docker Compose Deployment** — Containerized deployment with all microservices, database, and frontend
- [ ] **CI/CD Pipeline** — Automated testing, model evaluation, and deployment pipeline
- [ ] **Model Registry** — Versioned model storage with performance tracking over time
- [ ] **Web Scraper Service** — Background service for continuous data collection from football data sources
- [ ] **Multi-language Support** — Dashboard and reports in multiple languages
- [ ] **Mobile App** — Companion mobile application for push notifications on predictions

---

## Contributing

Contributions are welcome! Here's how to get started:

1. **Fork** the repository
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Make your changes** — ensure all existing tests pass
4. **Add tests** for new functionality
5. **Run the test suite**:
   ```bash
   python -m pytest tests/ -q -k "not slow" --tb=short
   ```
6. **Commit** your changes (`git commit -m 'Add amazing feature'`)
7. **Push** to the branch (`git push origin feature/amazing-feature`)
8. **Open a Pull Request**

### Guidelines
- Follow the existing code style (PEP 8, existing patterns)
- All new modules should have corresponding test files
- Add synthetic data fixtures to `tests/conftest.py` for isolated tests
- If adding a new engine, add it to `worldcup/` and update the entry in `run_explain.py` if applicable
- Mark slow tests with `@pytest.mark.slow`
- Include docstrings for all public functions

---

## License

```
MIT License

Copyright (c) 2026 FIFA World Cup Predictor AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Acknowledgements

### Open Source Libraries
- [XGBoost](https://github.com/dmlc/xgboost) — Gradient boosting framework
- [LightGBM](https://github.com/microsoft/LightGBM) — Gradient boosting framework
- [scikit-learn](https://scikit-learn.org/) — Machine learning toolkit
- [SHAP](https://github.com/shap/shap) — Model interpretability
- [Pandas](https://pandas.pydata.org/) — Data manipulation
- [NumPy](https://numpy.org/) — Numerical computing
- [Matplotlib](https://matplotlib.org/) — Visualization
- [Plotly](https://plotly.com/) — Interactive visualizations
- [FastAPI](https://fastapi.tiangolo.com/) — API framework (testing)
- [Chart.js](https://www.chartjs.org/) — JavaScript charting (dashboard)
- [Tailwind CSS](https://tailwindcss.com/) — CSS framework (dashboard)
- [pytest](https://pytest.org/) — Testing framework

### Football Data
- Historical World Cup metadata sourced from publicly available tournament records
- FIFA ranking methodology reference for Elo-based ranking implementation
- Player valuation concepts inspired by Transfermarkt market value models

---

<p align="center">
  <b>FIFA World Cup Predictor AI</b><br>
  Built with Python, XGBoost, and a lot of football data.
</p>
