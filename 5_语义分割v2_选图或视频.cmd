@echo off
chcp 65001 >nul
setlocal
"%~dp0runtime\python.exe" -B -X utf8 "%~dp0semantic\infer_semantic.py" --preview %*
echo.
pause
