@echo off
setlocal
cd /d "%~dp0"
title Streamlit - Limite de 1000 MB
set "APP=app.py"
if not exist "%APP%" (
    echo Arquivo %APP% nao encontrado nesta pasta.
    echo Edite este BAT e troque app.py pelo nome do seu arquivo Python.
    pause
    exit /b 1
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run "%APP%" --server.maxMessageSize 1000 --server.headless false
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -m streamlit run "%APP%" --server.maxMessageSize 1000 --server.headless false
) else (
    streamlit run "%APP%" --server.maxMessageSize 500 --server.headless false
)
if errorlevel 1 (
    echo.
    echo Nao foi possivel iniciar. Confira a mensagem acima.
    echo Se usa Conda, ative o ambiente correto antes de executar este BAT.
    pause
)
endlocal
