@echo off
cd /d "%~dp0"
set "ORBIT_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "ORBIT_PYTHON=.venv\Scripts\python.exe"
"%ORBIT_PYTHON%" -m app.main
