@echo off
setlocal
set "food_python=%~dp0runtime\python.exe"
if not exist "%food_python%" set "food_python=%~dp0..\runtime\python.exe"
if not exist "%food_python%" set "food_python=%~dp0..\.venv\Scripts\python.exe"
if not exist "%food_python%" (
    echo Run the setup in README.md first, or download the Windows release.
    pause
    exit /b 1
)
"%food_python%" -B -X utf8 "%~dp0infer_semantic.py" --demo --preview
if errorlevel 1 pause
