@echo off
cd %~dp0..\..\..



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

echo --- Esecuzione di pytest ---
pytest --ignore=logos-engine/tests/mocks logos-engine/tests

set pytest_exit_code=%errorlevel%

:end_script
echo.
echo --- Disattivazione ambiente Conda ---
call conda deactivate




echo.
echo --- Script di test terminato. ---
exit /b %pytest_exit_code%
