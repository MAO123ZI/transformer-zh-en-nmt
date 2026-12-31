@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo Starting DeepLab NMT platform...
echo Open http://127.0.0.1:8765 in your browser.
"%PY%" platform\server.py --host 127.0.0.1 --port 8765
pause
