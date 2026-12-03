FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUSTOMERIQ_ROOT=/app OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ENV CUSTOMERIQ_MODE=production
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE requirements-phase3.lock ./
COPY customeriq ./customeriq
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-phase3.lock && pip install --no-cache-dir --no-deps .
COPY marketing_campaign.csv ./
COPY runs ./runs
COPY technical_handoff ./technical_handoff
RUN python -c "from customeriq.data import audit_and_split; audit_and_split()"
RUN useradd --create-home --uid 10001 customeriq && chown -R customeriq:customeriq /app
USER customeriq
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "customeriq.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
