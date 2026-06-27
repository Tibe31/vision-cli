@echo off
REM ============================================================================
REM  Vision CLI — thin launcher.
REM  All orchestration now lives in the Python CLI (scripts/cli.py); this shell
REM  only checks for uv and hands off to it via `uv run` (which provisions the
REM  orchestration environment on demand). Arguments are forwarded, so both the
REM  interactive menu (no args) and direct commands work:
REM      vision.bat                  -> interactive menu
REM      vision.bat train 1230 st1   -> direct command
REM ============================================================================
setlocal

where uv >nul 2>&1
if errorlevel 1 (
    echo =====================================================================
    echo  ERRORE: 'uv' non e' installato o non e' nel PATH.
    echo  Installa uv da https://docs.astral.sh/uv/ e riavvia questo script.
    echo =====================================================================
    pause
    exit /b 1
)

for %%p in ("%~dp0..\..") do set "ENGINE_ROOT=%%~fp"

uv run --project "%ENGINE_ROOT%" python "%~dp0..\cli.py" %*

endlocal
