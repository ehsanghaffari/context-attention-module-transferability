@echo off
setlocal
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8
python campaign.py all %*
exit /b %ERRORLEVEL%
