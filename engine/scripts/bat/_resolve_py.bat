@echo off
REM ============================================================================
REM  _resolve_py.bat — resolve the Python interpreter for a uv environment.
REM
REM  Usage:   call "%~dp0_resolve_py.bat" <env>
REM             <env> = "engine"  -> orchestration env (engine/)
REM                   = <task>    -> engine/envs/<task>/
REM
REM  On return the variable RESOLVED_PY holds the absolute path to the
REM  interpreter inside that environment's .venv. If the .venv does not exist
REM  yet it is created on demand with `uv sync` (uv downloads the pinned
REM  Python and the dependencies).
REM ============================================================================
setlocal enabledelayedexpansion

set "ENV_NAME=%~1"
if "%ENV_NAME%"=="" (
    echo [ERRORE] _resolve_py.bat richiede il nome dell'ambiente.>&2
    endlocal & set "RESOLVED_PY=" & exit /b 1
)

REM Engine root = two levels above scripts\bat\
for %%p in ("%~dp0..\..") do set "ENGINE_ROOT=%%~fp"

if /I "%ENV_NAME%"=="engine" (
    set "PROJ_DIR=%ENGINE_ROOT%"
) else (
    set "PROJ_DIR=%ENGINE_ROOT%\envs\%ENV_NAME%"
)

if not exist "!PROJ_DIR!\pyproject.toml" (
    echo [ERRORE] Ambiente uv non trovato: !PROJ_DIR!>&2
    endlocal & set "RESOLVED_PY=" & exit /b 1
)

set "VENV_PY=!PROJ_DIR!\.venv\Scripts\python.exe"
if not exist "!VENV_PY!" (
    echo [uv] Ambiente '%ENV_NAME%' non ancora creato. Eseguo 'uv sync'...
    call uv sync --project "!PROJ_DIR!"
    if errorlevel 1 (
        echo [ERRORE] 'uv sync' fallito per '%ENV_NAME%'.>&2
        endlocal & set "RESOLVED_PY=" & exit /b 1
    )
)

endlocal & set "RESOLVED_PY=%VENV_PY%" & exit /b 0
