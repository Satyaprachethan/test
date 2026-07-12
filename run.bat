@echo off
echo Starting Persona Clone...
pip install -r requirements.txt -q
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
