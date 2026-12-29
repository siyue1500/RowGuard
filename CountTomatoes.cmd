@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHON=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
"%PYTHON%" "%~dp0count_tomatoes.py" %*
set "result=%ERRORLEVEL%"
if not "%result%"=="0" echo Failed. See docs\count.zh-CN.md for input and installation requirements.
if "%~1"=="" pause
exit /b %result%
