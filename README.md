# MLOps MiniDeploy

A minimal but *real* MLOps pattern:
- Reproducible training (`src/train.py`) → saves `model.pkl`, `feature_names.json`, `metrics.json`.
- Prediction API (FastAPI) with input validation, logging, basic drift check, Prometheus metrics.
- Containerized with Docker + `docker-compose`.
- CI: lint, tests, build (GitHub Actions).
- Makefile + pre-commit to enforce quality.

## Quickstart

```bash
git clone https://github.com/<your-username>/mlops-minideploy.git
cd mlops-minideploy
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pre-commit install
