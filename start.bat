@echo off
title TradeWhisper Server
cd /d "%~dp0"
echo ================================================================================
echo                        Starting TradeWhisper Server...
echo ================================================================================
echo.

if not exist "venv\Scripts\activate.bat" (
    echo Error: Virtual environment not found. Please ensure the "venv" folder exists.
    pause
    exit /b 1
)

call .\venv\Scripts\activate.bat
python -u multi_stream_transcriber.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo Server stopped with exit code %ERRORLEVEL%.
    pause
)
