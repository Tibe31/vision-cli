@echo off

REM Imposta la directory di lavoro alla root del progetto (3 livelli sopra questo script)
pushd %~dp0..\..\..

echo.
echo --- Esecuzione di pytest ---

REM Esegui pytest con opzioni di verbosità (-v) e per mostrare i print (-s)
pytest -v -s --ignore=ai-engine/tests/mocks ai-engine/tests/

set pytest_exit_code=%errorlevel%

REM Ritorna alla directory originale
popd

exit /b %pytest_exit_code%
