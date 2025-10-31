@echo off

REM Imposta la directory di lavoro alla root del progetto (3 livelli sopra questo script)
pushd %~dp0..\..\..

echo --- Attivazione ambiente Conda 'tests' ---
call conda activate tests
if errorlevel 1 (
    echo.
    echo ERRORE: Impossibile attivare l'ambiente Conda 'tests'.
    goto end_script
)

echo.
echo --- Verifica dipendenze di tests ---
pip show pytest >nul 2>&1 || (echo Installazione di pytest... && pip install pytest)
pip show dvc >nul 2>&1 || (echo Installazione di dvc... && pip install dvc)

echo.
echo --- Esecuzione di pytest ---

REM Esegui pytest con opzioni di verbosità (-v) e per mostrare i print (-s)
python -m pytest -v -s --ignore=ai-engine/tests/mocks ai-engine/tests/

set pytest_exit_code=%errorlevel%

:end_script
echo.
echo --- Disattivazione ambiente Conda ---
call conda deactivate


REM Ritorna alla directory originale
popd

echo.
echo --- Script di test terminato. ---
pause

exit /b %pytest_exit_code%
