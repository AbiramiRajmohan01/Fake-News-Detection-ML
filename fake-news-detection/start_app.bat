@echo off
title Fake News Detection App
color 0A
echo ============================================
echo   FAKE NEWS DETECTION - Starting Server
echo ============================================
echo.
cd "c:\Users\Abirami R\Downloads\fake-news-detection\fake-news-detection"
echo Starting Flask server...
echo.
echo Server will be available at: http://localhost:5000
echo.
echo Opening browser in 3 seconds...
timeout /t 3 /nobreak >nul
start http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo ============================================
python app.py
