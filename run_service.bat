@echo off
echo ========================================================
echo Starting DermAI Diagnostics Studio (EfficientNet-B0)
echo Serving Interactive Testing UI at: http://localhost:5000
echo Swagger API Documentation at:      http://localhost:5000/docs
echo ========================================================

start "" http://localhost:5000
python -m uvicorn api:app --host 127.0.0.1 --port 5000 --reload
pause
