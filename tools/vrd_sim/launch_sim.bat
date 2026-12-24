@echo off
chcp 65001 >nul
cd /d "%~dp0"
python "%~dp0server.py" --port 8765 --open
pause
