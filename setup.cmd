@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File setup.ps1 cuda
if errorlevel 1 (echo Setup failed. & pause & exit /b 1)
pause
