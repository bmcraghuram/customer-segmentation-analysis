FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUSTOMERIQ_ROOT=/app OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ENV CUSTOMERIQ_MODE=production
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE ./
COPY customeriq ./customeriq
RUN pip install --no-cache-dir numpy==2.5.5 scikit-learn==1.9.1 '.[boosting]'
COPY marketing_campaign.csv ./
COPY runs/v1 ./runs/v1
COPY technical_handoff ./technical_handoff
RUN python -m customeriq.cli audit
RUN useradd --create-home --uid 10001 customeriq && chown -R customeriq:customeriq /app
USER customeriq
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "customeriq.api:app", "--host", "0.0.0.0", "--port", "8000"]
