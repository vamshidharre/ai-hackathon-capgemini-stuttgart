@echo off
REM Double-click to start the Agentic AutoML demo UI (Windows).
cd /d "%~dp0"
echo Getting the latest version ...
git pull
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python environment ...
  py -m venv .venv
)
echo Installing / checking packages ...
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
echo Starting the app - your browser opens at http://localhost:8501
echo Close this window or press Ctrl+C to stop.
".venv\Scripts\python.exe" -m streamlit run ui\app.py
pause
