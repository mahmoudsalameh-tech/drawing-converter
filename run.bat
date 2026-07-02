@echo off
cd /d "%~dp0"
echo Starting PDF to DXF converter at http://localhost:5000 ...
start "" http://localhost:5000
python app.py
