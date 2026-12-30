FROM python:3.10.14-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /opt/project
RUN mkdir /opt/replay && chown 10001:10001 /opt/replay

FROM base AS api
COPY infra/serving/requirements-api.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY src /opt/project/src
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS dashboard
COPY infra/serving/requirements-dashboard.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY frontend /opt/project/frontend
USER 10001:10001
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "frontend/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]

FROM base AS producer
COPY infra/serving/requirements-producer.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY src /opt/project/src
USER 10001:10001
CMD ["python", "-m", "src.streaming.producer"]
