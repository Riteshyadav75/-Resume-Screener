@echo off
echo Installing requirements (first time only)...
python -m pip install -r requirements.txt
echo.
echo Starting Resume Screener...
python resume_screener.py
pause
