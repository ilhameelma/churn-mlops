FROM python:3.14-slim
LABEL org.opencontainers.image.source="https://github.com/ilhameelma/churn-mlops"
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/app.py src/app.py
RUN touch src/__init__.py
COPY model/ model/
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
