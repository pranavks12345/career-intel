# Career Intel - AI-Powered Career Coach

Real agentic AI system for interview preparation with ML-powered scoring.

## Features

- **Agentic AI**: Planner → Executor → Critic → Synthesizer architecture with 5 specialist agents
- **ML Scoring**: 60+ features, stacked ensemble (XGBoost, LightGBM, etc.), SHAP explanations
- **Real-time Streaming**: Watch agents think via WebSocket
- **Data Pipeline**: Collects from Reddit, HuggingFace, Claude generation

## Quick Start

```bash
# 1. Clone and setup
cd career-intel
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env

# 2. Run setup (installs deps, collects data, trains ML)
python scripts/setup.py

# 3. Start the app
python scripts/run.py

# 4. Open http://localhost:3000
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      USER REQUEST                            │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  PLANNER AGENT                                               │
│  Decomposes into tasks with dependencies                    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  EXECUTOR (Parallel)                                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐       │
│  │ Research │ │  Coach   │ │ Scoring  │ │ Content  │       │
│  │  Agent   │ │  Agent   │ │  Agent   │ │  Agent   │       │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  CRITIC AGENT                                                │
│  Reviews outputs, can reject and retry                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  SYNTHESIZER AGENT                                           │
│  Combines all outputs into cohesive response                │
└─────────────────────────────────────────────────────────────┘
```

## ML Pipeline

```
Data Sources          Features              Models
├── Reddit       →    ├── Linguistic    →   ├── XGBoost
├── HuggingFace  →    ├── Structural    →   ├── LightGBM
├── Claude Gen   →    ├── Semantic      →   ├── GradientBoosting
                      ├── STAR detect   →   ├── RandomForest
                      └── 60+ total     →   └── Stacked Ensemble
                                                    │
                                             Calibration + SHAP
```

## Project Structure

```
career-intel/
├── agents/
│   └── crew.py          # Agentic AI system (Planner, Executor, Critic, Synthesizer)
├── data/
│   └── collect.py       # Reddit scraper, HF loader, Claude generator
├── ml/
│   └── pipeline.py      # Feature extraction, ensemble, calibration, SHAP
├── api/
│   └── server.py        # FastAPI with WebSocket streaming
├── frontend/
│   └── src/App.jsx      # React UI with agent streaming
└── scripts/
    ├── setup.py         # One-click setup
    └── run.py           # Start the app
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/prepare` | POST | Generate interview preparation |
| `/api/questions` | POST | Generate tailored questions |
| `/api/score` | POST | Score an answer with ML |
| `/api/coach` | POST | Get coaching on an answer |
| `/api/content` | POST | Generate career documents |
| `/api/negotiate` | POST | Salary negotiation advice |
| `/ws` | WebSocket | Real-time agent streaming |

## Tech Stack

- **Backend**: FastAPI, WebSocket, Anthropic API
- **ML**: scikit-learn, XGBoost, LightGBM, SHAP, spaCy, sentence-transformers
- **Frontend**: React, Tailwind CSS, Vite
- **Data**: Reddit API, HuggingFace Datasets, Claude Generation

## Cost

| Component | Cost |
|-----------|------|
| Data collection (300 Claude examples) | ~$2 |
| Using the app | ~$0.05-0.10 per request |

## Resume Bullet Points

- Built agentic AI system with Planner→Executor→Critic→Synthesizer architecture, coordinating 5 specialist agents with parallel task execution and quality gates
- Developed ML pipeline with 60+ engineered features, stacked ensemble (XGBoost, LightGBM), calibrated confidence scores, and SHAP interpretability
- Created multi-source data collection pipeline aggregating 1000+ training examples from Reddit scraping, HuggingFace datasets, and LLM-bootstrapped generation
- Implemented real-time agent streaming via WebSocket for transparent AI decision-making visualization
