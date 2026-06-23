@echo off
setlocal

echo Avvio labelImg tramite ambiente uv 'labelimg'...

call "%~dp0_resolve_py.bat" labelimg
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv 'labelimg'.
    pause
    exit /b 1
)

REM The labelImg console entry point lives next to the venv interpreter.
for %%d in ("%RESOLVED_PY%") do set "VENV_SCRIPTS=%%~dpd"
call "%VENV_SCRIPTS%labelImg.exe"

endlocal
