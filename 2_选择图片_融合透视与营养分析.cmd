@echo off
chcp 65001 >nul
setlocal
if "%~1"=="" (
    "%~dp0runtime\python.exe" -B -X utf8 "%~dp0pipeline\run_full_pipeline.py" --pick --preview
) else (
    "%~dp0runtime\python.exe" -B -X utf8 "%~dp0pipeline\run_full_pipeline.py" --image "%~1" --preview
)
echo.
pause
