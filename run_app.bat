@echo off
setlocal
cd /d "%~dp0"

title Chart Viewer Pro - Launcher

echo ============================================================
echo   Chart Viewer Pro - Environment Setup & Dual Launcher
echo ============================================================

REM 1. Create virtual environment (.venv) if it does not exist
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python was not found in PATH. Please install Python 3.10+.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Virtual environment ^(.venv^) already exists.
)

REM 2. Upgrade pip & install dependencies
echo [2/4] Verifying and installing required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
if exist "requirements.txt" (
    ".venv\Scripts\pip.exe" install -r requirements.txt --quiet
) else (
    ".venv\Scripts\pip.exe" install streamlit plotly pandas numpy requests yfinance beautifulsoup4 scikit-learn tzdata matplotlib arabic-reshaper python-bidi --quiet
)

REM 3. Start Streamlit Web Dashboard in its own background console window
echo [3/4] Launching Streamlit Web Dashboard ^(http://localhost:8501^)...
start "Chart Viewer - Streamlit Web" ".venv\Scripts\python.exe" -m streamlit run chart_viewer_app.py --server.headless false

REM Short pause so Streamlit initializes the shared SQLite/Pickle lock cleanly
timeout /t 3 /nobreak >nul

REM 4. Start Tkinter Desktop Window
echo [4/4] Launching Tkinter Desktop Window...
start "Chart Viewer - Desktop GUI" ".venv\Scripts\pythonw.exe" chart_viewer_app.py

echo.
echo Both interfaces are now running!
echo  - Streamlit Web UI : http://localhost:8501
echo  - Desktop GUI      : Active Tkinter Window
echo.
exit /b 0