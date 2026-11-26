# maia-be on Cloud Run: KAI's pipeline on maia-db (plan section 5). Its own service, internal ingress only (the EU dashboard's
# nginx forwards /api/ to it through the private network), 0 instances when idle. It reads maia-db as maia_read over Cloud SQL's
# private IP and checks the dashboard's login cookie itself (app/main.py who_from_cookie). Keys and the database URL come from
# Secret Manager at start-up (deploy_cloudrun.sh); nothing secret is in the image. Built by Cloud Build from this folder;
# .gcloudignore lists exactly what is sent (never .env).
FROM docker.io/library/python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
WORKDIR /opt/maia
# dependencies first: this layer stays cached when only the app code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
RUN useradd --system --uid 10001 maia && chmod -R a+rX /opt/maia
USER maia
EXPOSE 8080
# one worker: the search runs in threads (main.prepare); Cloud Run adds instances when it gets busy (--concurrency)
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 75 --no-access-log"]
