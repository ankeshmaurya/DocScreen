@echo off
REM Starts DocScreen: the API and the built reviewer UI on http://localhost:8000
REM First time only:  pip install -r requirements.txt   (and optionally: python scripts\warm_models.py)
set PYTHONPATH=%CD%
python -m uvicorn docscreen.api.main:app --host 127.0.0.1 --port 8000
