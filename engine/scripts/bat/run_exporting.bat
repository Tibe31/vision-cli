@echo off
setlocal enabledelayedexpansion

REM --- Ambiente uv di orchestrazione ---
call "%~dp0_resolve_py.bat" engine
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv 'engine'.
    pause
    exit /b 1
)
set "ORCH_PY=%RESOLVED_PY%"

REM --- Script per l'esportazione di modelli in ONNX ---
REM --- Richiesta Input Utente ---
echo Inserisci il nome della commessa (es. 1230):
set /p commessa=
if not defined commessa (
    echo Errore: Nessuna commessa inserita. Script terminato.
    pause
    exit /b
)

REM --- Percorso allo script Python ---
set "export_script_path_py=%~dp0..\onnx_export\export_onnx_model.py"

REM --- Fase 1: Selezione del modello (env di orchestrazione, import leggeri) ---
for /f "tokens=1,2" %%a in ('"%ORCH_PY%" "!export_script_path_py!" !commessa! --stage select_modello') do (
    set "modello=%%a"
    set "model_type=%%b"
)

if not defined modello (
    echo.
    echo Utente ha annullato la selezione o si e' verificato un errore.
    echo Script terminato.
	echo.
    pause
    exit /b
)

if not defined model_type (
    echo ERRORE: Impossibile determinare il tipo di modello per !modello!.
    pause
    exit /b
)

echo.
echo --- Riepilogo ---
echo.
echo  Commessa:     %commessa%
echo  Modello:      !modello!
echo  Tipo:         !model_type!
echo.
echo -----------------
echo.

set "env_to_activate=!model_type!"
if "!env_to_activate!"=="yolov5_segmentation" set "env_to_activate=object_detection"

echo Preparazione ambiente uv: '!env_to_activate!'
call "%~dp0_resolve_py.bat" "!env_to_activate!"
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv '!env_to_activate!'.
    pause
    exit /b 1
)
set "TASK_PY=%RESOLVED_PY%"
echo Ambiente pronto.
pause


REM --- Fase 2: Esecuzione dell'esportazione ---
echo.
echo Esecuzione dello script di esportazione...

REM Assicura che Python possa importare i moduli in scripts/
for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
set "PYTHONPATH=!SCRIPTS_DIR!;%PYTHONPATH%"

"%TASK_PY%" "!export_script_path_py!" %commessa% !modello! --stage select_and_export

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di esportazione sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause
