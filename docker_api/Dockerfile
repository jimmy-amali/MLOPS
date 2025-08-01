FROM python:3.9-slim

WORKDIR /app

COPY docker_api/requirements.txt ./
RUN pip install  -r requirements.txt

COPY docker_api/api.py ./api.py
COPY docker_api/src ./src

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
# docker compose build --no-cache nginx