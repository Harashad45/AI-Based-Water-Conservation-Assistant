#!/usr/bin/env bash
set -e

echo "=== Azure App Service Startup Initialized ==="

if [ -d "/home/site/wwwroot" ]; then
    cd /home/site/wwwroot
fi

export PYTHONUNBUFFERED=1
export MLFLOW_TRACKING_URI="file:./mlruns"

if [ -f "/antenv/bin/activate" ]; then
    source /antenv/bin/activate
elif [ -f "/home/site/wwwroot/antenv/bin/activate" ]; then
    source /home/site/wwwroot/antenv/bin/activate
fi

if ! python -c "import streamlit" 2>/dev/null; then
    echo "Streamlit not found. Installing dependencies..."
    python -m pip install --no-cache-dir -r requirements.txt
fi

APP_PORT="${PORT:-8000}"
echo "Starting Streamlit on port: $APP_PORT"

exec python -m streamlit run src/app.py \
    --server.port "$APP_PORT" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false
