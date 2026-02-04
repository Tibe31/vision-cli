@echo off
setlocal enabledelayedexpansion

echo.
echo --- Avvio Preprocessing Immagini ---
echo.

REM Activate the desired conda environment
echo Attivazione dell'ambiente Conda: 'preprocessing'
call conda activate preprocessing
if errorlevel 1 (
    echo ERRORE: Impossibile attivare l'ambiente Conda 'preprocessing'.
    echo Verificare che l'ambiente sia installato correttamente.
    pause
    goto end
)

python "%~dp0\preprocessing-tool\src\app.py"

echo Disattivazione ambiente Conda...
call conda deactivate
echo.
