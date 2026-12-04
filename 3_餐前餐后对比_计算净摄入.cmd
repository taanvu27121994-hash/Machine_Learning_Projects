@echo off
chcp 65001 >nul
setlocal
if not "%~2"=="" (
    "%~dp0runtime\python.exe" -B -X utf8 "%~dp0pipeline\run_full_pipeline.py" --before "%~1" --after "%~2" --preview
) else (
    "%~dp0runtime\python.exe" -B -X utf8 "%~dp0pipeline\run_full_pipeline.py" --pick-before-after --preview
)
echo.
pause
