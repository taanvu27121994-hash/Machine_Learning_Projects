@echo off
chcp 65001 >nul
setlocal
"%~dp0runtime\python.exe" -B -X utf8 "%~dp0instance\infer_seg.py" --demo --preview
echo.
pause
