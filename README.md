# Career Intel

**An agentic AI interview coach.** Career Intel breaks an interview-prep request into tasks, runs them through five specialist AI agents, and scores your answers with a machine-learning model that explains its reasoning.

## Highlights

- **Multi-agent orchestration.** A planner decomposes each request into tasks, an executor runs them in sequence or in parallel, and a critic gates quality with rejection and retry before a synthesizer combines the results.
- **Five specialist agents.** Research, Coach, Scorer, Content, and Negotiation.
- **ML answer scoring.** A stacked ensemble (XGBoost, LightGBM, GradientBoosting, RandomForest) trained on 60+ linguistic features, with calibrated outputs and SHAP explanations.
- **Live progress.** Agent updates stream to the browser over WebSocket.
- **Multi-source training data.** Reddit posts, HuggingFace datasets, and LLM-generated question-answer pairs.

## Architecture

```
React + Vite UI
      │  HTTP / WebSocket
      ▼
FastAPI server (api/server.py)
      │
      ▼
CareerIntelCrew (agents/crew.py)
  Planner → Executor → Specialists → Critic → Synthesizer
      │                     │
      ▼                     ▼
ML scoring               Claude API
(ml/pipeline.py)
```

## Quick start

You need an Anthropic API key.

```bash
cp .env.example .env          # then set ANTHROPIC_API_KEY in .env
python scripts/setup.py       # installs dependencies, collects data, trains the ML model
python scripts/run.py         # starts the backend and frontend
```

Then open **http://localhost:3000**. The backend runs on **http://localhost:8000**.

`setup.py` skips steps that are already complete, so re-running it is safe.

## Project structure

| Path | What it does |
|---|---|
| `agents/crew.py` | Planner, executor, specialist agents, critic, and synthesizer, plus short- and long-term memory |
| `ml/pipeline.py` | Feature extraction (60+ features), stacked ensemble, calibration, and SHAP explanations |
| `data/collect.py` | Collects training data from Reddit, HuggingFace, and LLM generation |
| `api/server.py` | FastAPI app with REST endpoints and a WebSocket for streaming updates |
| `frontend/` | React, Vite, and Tailwind interface |
| `scripts/` | `setup.py` (one-time setup) and `run.py` (starts both servers) |

## API overview

| Endpoint | Purpose |
|---|---|
| `POST /api/prepare` | Prepare context for a candidate and role |
| `POST /api/questions` | Generate interview questions |
| `POST /api/score` | Score an answer with the ML pipeline |
| `POST /api/coach` | Get coaching feedback on an answer |
| `POST /api/content` | Generate supporting content |
| `POST /api/negotiate` | Generate negotiation guidance |
| `POST /api/interview/start` | Start a mock interview session |
| `POST /api/interview/{session_id}/answer` | Submit an answer within a session |
| `WS /ws` | Stream agent progress in real time |

## Tech stack

- **Backend:** FastAPI, WebSocket, Anthropic API
- **ML:** scikit-learn, XGBoost, LightGBM, SHAP, spaCy, sentence-transformers
- **Frontend:** React, Tailwind CSS, Vite
- **Data:** Reddit API, HuggingFace Datasets

## Author

Pranav Kumarsubha · [LinkedIn](https://linkedin.com/in/pranav-kumarsubha) · [Portfolio](https://github.com/pranavks12345)
