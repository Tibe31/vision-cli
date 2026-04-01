@echo off
REM ---------------------------------------------------------------------------
REM run_pytest.bat — Run the full test suite for logos-engine.
REM
REM Works in both configurations:
REM   • Standalone clone:  cd path\to\logos-engine && scripts\bat\run_pytest.bat
REM   • Monorepo layout:   the BAT is always invoked from inside logos-engine
REM
REM %~dp0 = scripts\bat\  →  ..\..  =  logos-engine root  ✓
REM ---------------------------------------------------------------------------

set "pytest_exit_code=1"

REM Move to logos-engine root (two levels above this script)
cd %~dp0..\..

echo --- Attivazione ambiente Conda 'tests' ---
call conda activate tests
if errorlevel 1 (
    echo.
    echo ERRORE: Impossibile attivare l'ambiente Conda 'tests'.
    goto end_script
)

echo.
echo --- Verifica dipendenze ---
pip show pytest >nul 2>&1 || (echo Installazione di pytest... && pip install pytest)
pip show dvc    >nul 2>&1 || (echo Installazione di dvc...    && pip install dvc)

echo.
echo --- Esecuzione di pytest ---
pytest tests --ignore=tests/mocks -v

set pytest_exit_code=%errorlevel%

:end_script
echo.
echo --- Disattivazione ambiente Conda ---
call conda deactivate

echo.
echo --- Script di test terminato. Codice uscita: %pytest_exit_code% ---
exit /b %pytest_exit_code%
