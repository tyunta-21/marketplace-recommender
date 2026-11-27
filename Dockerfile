FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# по умолчанию: тесты и проверка воспроизводимости, база не нужна
CMD ["sh", "-c", "pytest -q && python -m src.repro"]
