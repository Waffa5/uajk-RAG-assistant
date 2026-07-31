@echo off
echo Starting UAJK Chatbot Backend...
start cmd /k "cd /d %~dp0 && python -m uvicorn api:app --reload"

echo Waiting for server to start...
timeout /t 8 /nobreak

echo Opening website...
start index.html

echo Done! Chatbot is running.