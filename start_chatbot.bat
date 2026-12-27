@echo off
echo Starting UAJK Chatbot Backend...
start cmd /k "cd /d %~dp0 && python -m uvicorn api:app --port 8001 --reload"

echo Waiting for server to start (this can take about a minute)...
:wait
timeout /t 2 /nobreak >nul
curl -s -o nul http://127.0.0.1:8001/
if errorlevel 1 goto wait

echo Opening website...
start index.html

echo Done! Chatbot is running.