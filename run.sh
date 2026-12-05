#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
$PY -m pip install -r requirements.txt && $PY seed_demo.py && $PY -m streamlit run app.py
