@echo off
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")

if not exist .venv (
    echo First run: creating Python environment...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Python 3.10 or newer was not found. Install it from python.org and tick "Add to PATH".
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
echo Installing / checking packages...
python -m pip install -q -r requirements.txt

if not exist .env (
    copy .env.example .env >nul
    echo.
    echo Paste your GEMINI_API_KEY into the Notepad window, save, and close it.
    notepad .env
)

streamlit run app.py
pause
