@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (set PY=py) else (set PY=python)
echo Installation des dependances...
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Echec de l'installation. Verifiez Python et votre connexion Internet.
  pause
  exit /b 1
)
echo.
echo Creation des comptes de demonstration...
%PY% seed_demo.py
echo.
echo Lancement de la plateforme (les modeles se reentrainent si les versions des librairies different).
%PY% -m streamlit run app.py
pause
