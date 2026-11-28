"""Azure App Service root entry point for Streamlit.

Allows Azure App Service to run the application either directly via
'python app.py' or via 'streamlit run app.py'.
"""
from pathlib import Path
import os
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if __name__ == "__main__" and "streamlit" not in sys.modules:
    src_app = ROOT_DIR / "src" / "app.py"
    port = os.environ.get("PORT", os.environ.get("WEBSITES_PORT", "8000"))
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(src_app),
        f"--server.port={port}",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
    ]
    sys.exit(subprocess.call(cmd))
else:
    import runpy
    src_app = ROOT_DIR / "src" / "app.py"
    runpy.run_path(str(src_app), run_name="__main__")
