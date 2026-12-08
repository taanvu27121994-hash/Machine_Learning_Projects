@echo off
chcp 65001 >nul
setlocal
"%~dp0.venv\Scripts\python.exe" -B -X utf8 "%~dp0scripts\09_visualize_r3.py"
echo.
start "" "%~dp0results\figures_r3"
pause
