@echo off
setlocal
cd /d "%~dp0\.."
powershell -ExecutionPolicy Bypass -File ".\my_traffic_system\start_system.ps1"
endlocal
