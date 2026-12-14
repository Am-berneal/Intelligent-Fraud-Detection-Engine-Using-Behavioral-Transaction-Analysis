# Backend image: trains the fraud model at container start (same
# Code.py used for local dev) and serves the API with gunicorn
# instead of Flask's development server.

FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal - scikit-learn/numpy/pandas wheels cover
# almost everything needed on this base image already.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Code.py .

# fraud_model.pkl, fraud_ledger.json, model_governance_ledger.json,
# and models/ are generated at container start by initialize_app()
# (see Code.py) - not copied in, so every container boot retrains
# fresh and gets a clean governance-ledger entry for that run.

EXPOSE 5000

# Basic container-level health check, using the app's own /health
# endpoint (reports whether the model finished training and loaded).
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

# gunicorn imports Code.py as a module, which runs initialize_app()
# at import time (not inside `if __name__ == "__main__"`), so the
# model is trained and ledgers are initialized before gunicorn starts
# accepting requests. Single worker: the in-memory ledger_chain /
# model_ledger_chain / drift_log globals are not process-safe across
# multiple workers (see README's Docker section for the tradeoff).
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "120", "Code:app"]
