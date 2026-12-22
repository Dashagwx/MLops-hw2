# Та же версия Python, на которой обучена модель
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# Зависимости отдельным слоем: при новой модели они не переустанавливаются
ARG PIP_INDEX_URL=https://pypi.org/simple/
COPY requirements-serve.txt .
RUN pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements-serve.txt

COPY src/__init__.py src/features.py src/
COPY service/ service/
COPY monitoring/__init__.py monitoring/drift.py monitoring/rules.yaml monitoring/
# Эталонные данные для службы drift: в Kubernetes их не смонтировать с компьютера
COPY data/processed/ data/processed/
COPY data/feedback/ data/feedback/
COPY models/model.joblib models/

# Не запускаем сервис от root
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
