@echo off
REM ---------------------------------------------------------------------------
REM run_pytest.bat — Run the full test suite using the uv "tests" environment.
REM
REM   %~dp0 = scripts\bat\  →  ..\..  =  engine root
REM ---------------------------------------------------------------------------
setlocal

set "pytest_exit_code=1"
for %%p in ("%~dp0..\..") do set "ENGINE_ROOT=%%~fp"

REM Prepare (and, if needed, create) the uv "tests" environment.
call "%~dp0_resolve_py.bat" tests
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv 'tests'.
    goto end_script
)

REM Run from the engine root so pytest picks up pyproject.toml and tests/.
cd /d "%ENGINE_ROOT%"

echo.
echo --- Esecuzione di pytest ---
"%RESOLVED_PY%" -m pytest tests --ignore=tests/mocks -v
set pytest_exit_code=%errorlevel%

:end_script
echo.
echo --- Script di test terminato. Codice uscita: %pytest_exit_code% ---
endlocal & exit /b %pytest_exit_code%
