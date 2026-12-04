@echo off
chcp 65001 >nul
setlocal
"%~dp0runtime\python.exe" -B -X utf8 "%~dp0pipeline\run_full_pipeline.py" --demo --preview
echo.
pause
