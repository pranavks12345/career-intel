# Career Intel - AI-Powered Career Coach

Real agentic AI system for interview preparation with ML-powered scoring.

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

## Tech Stack

- **Backend**: FastAPI, WebSocket, Anthropic API
- **ML**: scikit-learn, XGBoost, LightGBM, SHAP, spaCy, sentence-transformers
- **Frontend**: React, Tailwind CSS, Vite
- **Data**: Reddit API, HuggingFace Datasets, Claude Generation

