#!/usr/bin/env bash
set -e

echo "=== Azure App Service Startup Initialized ==="

# 1. Navigate to application directory (handle both /home/site/wwwroot and extracted /tmp directories)
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

if [ ! -f "src/app.py" ]; then
    echo "src/app.py not found in $SCRIPT_DIR, searching..."
    FOUND_PATH="$(find /tmp /home/site/wwwroot -name "app.py" 2>/dev/null | grep "src/app.py" | head -n 1)"
    if [ -n "$FOUND_PATH" ]; then
        cd "$(dirname "$(dirname "$FOUND_PATH")")"
        echo "Found application directory: $(pwd)"
    fi
fi

export PYTHONUNBUFFERED=1
export MLFLOW_TRACKING_URI="file:./mlruns"

# 2. Activate Azure App Service Python virtualenv if it exists
if [ -f "/antenv/bin/activate" ]; then
    echo "Activating /antenv virtualenv..."
    source /antenv/bin/activate
elif [ -f "./antenv/bin/activate" ]; then
    echo "Activating ./antenv virtualenv..."
    source "./antenv/bin/activate"
elif [ -f "/home/site/wwwroot/antenv/bin/activate" ]; then
    echo "Activating /home/site/wwwroot/antenv virtualenv..."
    source /home/site/wwwroot/antenv/bin/activate
fi

# 3. Verify or install dependencies
if ! python -c "import streamlit" 2>/dev/null; then
    echo "Streamlit not found. Installing dependencies from requirements.txt..."
    python -m pip install --no-cache-dir -r requirements.txt
fi

# 4. Determine port (default to 8000 for Azure App Service)
APP_PORT="${PORT:-8000}"
echo "Starting Streamlit on port: $APP_PORT"

exec python -m streamlit run src/app.py \
    --server.port "$APP_PORT" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false
