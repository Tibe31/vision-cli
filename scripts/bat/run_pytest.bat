@echo off

REM Imposta la directory di lavoro alla root del progetto (3 livelli sopra questo script)
pushd %~dp0..\..\..

REM echo --- Attivazione ambiente Conda 'tests' ---
REM call conda activate tests
REM if errorlevel 1 (
REM     echo.
REM     echo ERRORE: Impossibile attivare l'ambiente Conda 'tests'.
REM     goto end_script
REM )
REM 
REM echo.
REM echo --- Verifica dipendenze di tests ---
REM pip show pytest >nul 2>&1 || (echo Installazione di pytest... && pip install pytest)
REM pip show dvc >nul 2>&1 || (echo Installazione di dvc... && pip install dvc)

echo.
echo --- Esecuzione di pytest ---

REM Esegui pytest con opzioni di verbosità (-v) e per mostrare i print (-s)
python -m pytest -v -s --ignore=ai-engine/tests/mocks ai-engine/tests/

set pytest_exit_code=%errorlevel%

REM :end_script
echo.
REM echo --- Disattivazione ambiente Conda ---
REM call conda deactivate


REM Ritorna alla directory originale
popd

echo.
echo --- Script di test terminato. ---
pause

exit /b %pytest_exit_code%
