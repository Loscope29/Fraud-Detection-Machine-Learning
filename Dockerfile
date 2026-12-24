FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY docker/model /opt/fraud-model
COPY .streamlit .streamlit
COPY pyproject.toml README.md ./
COPY fraud_detection ./fraud_detection

RUN python -m pip install --no-cache-dir \
        -r /opt/fraud-model/runtime-requirements.txt \
        "fastapi>=0.110,<1" \
        "httpx>=0.28,<1" \
        "streamlit>=1.50,<2" \
        "uvicorn>=0.29,<1" \
    && python -m pip install --no-cache-dir --no-deps .

RUN mkdir -p /home/appuser && chown 10001:10001 /home/appuser
ENV HOME=/home/appuser
USER 10001:10001

EXPOSE 8000 8501

CMD ["uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
