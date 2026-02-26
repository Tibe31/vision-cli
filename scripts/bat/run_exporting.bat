@echo off
setlocal enabledelayedexpansion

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
set "export_script_path_py=C:/AI_projects/ai-engine/scripts/onnx/export_onnx_model.py"

REM --- Fase 1: Selezione del modello e determinazione del tipo ---
REM Eseguiamo lo script Python in una modalità speciale per ottenere l'input dall'utente
REM e per determinare il tipo di modello. Lo script stamperà "modello model_type".

for /f "tokens=1,2" %%a in ('python "!export_script_path_py!" !commessa! --stage select_modello') do (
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
REM --- Attivazione Ambiente Conda ---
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
echo Attivazione dell'ambiente Conda: '!env_to_activate!'...

REM Tentativo robusto di attivazione conda
set "__conda_activated__=0"
if defined CONDA_EXE (
    for %%A in ("%CONDA_EXE%") do set "__conda_bat__=%%~dpAconda.bat"
    if exist "!__conda_bat__!" (
        call "!__conda_bat__!" activate !env_to_activate!
        if not errorlevel 1 set "__conda_activated__=1"
    )
)
if "%__conda_activated__%"=="0" (
    call conda activate !env_to_activate!
)

if errorlevel 1 (
    echo ERRORE: Impossibile attivare l'ambiente Conda '!env_to_activate!'.
    pause
    exit /b
)

echo Ambiente Conda attivato.
pause


REM --- Fase 2: Esecuzione dell'esportazione ---
echo.
echo Esecuzione dello script di esportazione...

REM Assicura che Python possa importare i moduli in scripts/
for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
set "PYTHONPATH=!SCRIPTS_DIR!;%PYTHONPATH%"

python "!export_script_path_py!" %commessa% !modello! --stage select_and_export

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di esportazione sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause
