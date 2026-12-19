FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.8,<3" \
    && pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home folio && chown folio:folio /app
COPY folio/ folio/
COPY static/ static/
USER folio
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=45s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health',timeout=3)"
CMD ["uvicorn","folio.app:app","--host","0.0.0.0","--port","8000"]
