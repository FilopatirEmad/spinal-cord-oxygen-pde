FROM python:3.11-slim
WORKDIR /app
COPY app/backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
RUN useradd -m -u 1000 user && chown -R user /app
USER user
WORKDIR /app/app/backend
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
