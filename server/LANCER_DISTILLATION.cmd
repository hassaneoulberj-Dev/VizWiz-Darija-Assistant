@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_server.ps1" -VisualModel distillation
pause
