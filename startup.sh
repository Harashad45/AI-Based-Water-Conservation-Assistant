#!/usr/bin/env bash
set -e

echo "=== Azure App Service Startup Initialized ==="

# Navigate to site root if in Azure App Service
if [ -d "/home/site/wwwroot" ]; then
    cd /home/site/wwwroot
fi

export PYTHONUNBUFFERED=1
export MLFLOW_TRACKING_URI="file:./mlruns"

# Ensure dependencies are available
if ! python -c "import streamlit" 2>/dev/null; then
    echo "Streamlit not found in current environment. Installing requirements..."
    python -m pip install --no-cache-dir -r requirements.txt
fi

# Determine port (Azure App Service sets $PORT, default to 8000)
APP_PORT="${PORT:-8000}"
echo "Binding Streamlit to port: $APP_PORT"

exec python -m streamlit run src/app.py \
    --server.port "$APP_PORT" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false
