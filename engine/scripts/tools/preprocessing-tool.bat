@echo off
setlocal

echo.
echo --- Avvio Preprocessing Immagini ---
echo.

REM Prepare (and, if needed, create) the uv "preprocessing" environment.
call "%~dp0..\bat\_resolve_py.bat" preprocessing
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv 'preprocessing'.
    pause
    goto end
)

"%RESOLVED_PY%" "%~dp0preprocessing-tool\src\app.py"

:end
echo.
endlocal
