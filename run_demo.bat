@echo off
title Multilingual RAG Voice Assistant - Jury Demo Launcher
cd /d "%~dp0"

echo ======================================================================
echo    Multilingual RAG Voice Assistant - Double-Click Launcher
echo ======================================================================
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_local.ps1"

pause

