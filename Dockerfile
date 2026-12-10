# Build the React dashboard with a same-origin API address.
FROM node:22-bookworm-slim AS frontend-build
WORKDIR /frontend
COPY ["frontend/Predictive Maintenance Dashboard/", "./"]
RUN npx --yes pnpm@10 install --frozen-lockfile
ENV VITE_API_BASE_URL=/demo-api
RUN npx --yes pnpm@10 exec vite build

# CPU-only runtime; no Apple MPS or CUDA dependencies are required.
FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-cloud.txt
COPY backend/ ./backend/
COPY src/ ./src/
COPY data/ ./data/
COPY outputs/ ./outputs/
COPY cloud_demo.py ./
COPY --from=frontend-build /frontend/dist /app/dashboard-dist
RUN test -f /app/dashboard-dist/index.html
EXPOSE 7860
CMD ["sh", "-c", "exec python -m uvicorn cloud_demo:app --host 0.0.0.0 --port ${PORT:-7860}"]
