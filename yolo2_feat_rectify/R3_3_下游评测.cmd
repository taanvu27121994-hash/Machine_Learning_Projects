@echo off
chcp 65001 >nul
setlocal
"%~dp0.venv\Scripts\python.exe" -B -X utf8 "%~dp0scripts\10_downstream_r3.py"
type "%~dp0results\r3_downstream_report.md"
echo.
pause
