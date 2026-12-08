@echo off
chcp 65001 >nul
setlocal
set "IMG=%~1"
if "%IMG%"=="" (
  for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.OpenFileDialog; $d.Filter='Images|*.jpg;*.jpeg;*.png;*.bmp'; if($d.ShowDialog() -eq 'OK'){$d.FileName}"`) do set "IMG=%%I"
)
if not defined IMG (
  echo No image selected.
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -B -X utf8 "%~dp0scripts\11_demo_single_image.py" --image "%IMG%"
echo.
pause
