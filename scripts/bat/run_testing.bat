@echo off
setlocal enabledelayedexpansion

REM --- Definizione dello script di configurazione centrale ---
set "config_script=C:/AI_projects/ai-engine/scripts/config_paths.py"

REM --- Richiesta Input Utente ---
echo Inserisci il nome della commessa (es. 1230):
set /p commessa=
if not defined commessa (
    echo Errore: Nessuna commessa inserita. Script terminato.
    pause
    exit /b
)
echo.

REM --- Chiamata allo script Python per la selezione interattiva del modello ---
for /f "delims=" %%i in ('python "!config_script!" parse_yaml') do set "parser_script=%%i"
set "modello="
set "model_type="
set "model_env="

if not exist "!parser_script!" (
    echo ERRORE: Script parser non trovato: !parser_script!
    pause
    exit /b
)

echo.
REM Cattura in modo sicuro le variabili (solo righe che iniziano con 'set ')
set "temp_vars_file=%TEMP%\artifact_test_vars.bat"
python "!parser_script!" %commessa% | findstr /B /I "set " > "!temp_vars_file!"
call "!temp_vars_file!"
del "!temp_vars_file!"

if not defined model_type (
    echo ERRORE: Impossibile trovare le informazioni per commessa '%commessa%' e modello '%modello%'.
    pause
    exit /b
)

REM --- Definizione dei percorsi dinamicamente ---
for /f "delims=" %%a in ('python "!config_script!" artifacts') do set "artifacts_root=%%a"
set "test_script_key=%model_type%_test"
for /f "delims=" %%i in ('python "!config_script!" !test_script_key!') do set "test_script_path=%%i"
set "test_script_path_win=!test_script_path:/=\!"

set "test_images_path=!artifacts_root!/%commessa%/%modello%/test_folder"
set "output_path=!artifacts_root!/%commessa%/%modello%/output"
set "model_path=!artifacts_root!/%commessa%/%modello%/models"

if not exist "!test_script_path_win!" (
    echo ERRORE: Script di test non trovato: !test_script_path_win!
    pause
    exit /b
)

echo --- RIEPILOGO ---
echo.
echo  Commessa:         %commessa%
echo  Modello:          %modello%
echo  Tipo:             %model_type%
echo  Ambiente Conda:   %model_env%
echo  Script Testing:   !test_script_path_win!
echo  Immagini di Test: !test_images_path!
echo  Cartella di Output: !output_path!
echo  Cartella Modello: !model_path!
echo.
echo -----------------
echo.

echo Attivazione dell'ambiente Conda: '%model_env%'
REM Tentativo robusto di attivazione conda: usa CONDA_EXE se disponibile
set "__conda_activated__=0"
if defined CONDA_EXE (
    for %%A in ("%CONDA_EXE%") do set "__conda_bat__=%%~dpAconda.bat"
    if exist "%__conda_bat__%" (
        call "%__conda_bat__%" activate %model_env%
        if not errorlevel 1 set "__conda_activated__=1"
    )
)
if "%__conda_activated__%"=="0" (
    call conda activate %model_env%
)
if errorlevel 1 (
    echo ERRORE: Impossibile attivare l'ambiente Conda '%model_env%'.
    pause
    exit /b
)
echo Ambiente Conda attivato.
echo.
echo Esecuzione dello script di testing...
echo.

if /I "%model_type%"=="anomaly_detection" (
    for /f "delims=" %%d in ('python "!config_script!" data') do set "data_root=%%d"
    set "config_path=!data_root!/%commessa%/%modello%/config.yaml"
    if not exist "!config_path!" (
        echo ERRORE: File di configurazione non trovato: !config_path!
        pause
        exit /b
    )
    echo Utilizzo config: !config_path!
    python "!test_script_path!" --config "!config_path!"
) else (
    REM Assicura che Python possa importare i moduli in scripts/
    for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
    set "PYTHONPATH=%SCRIPTS_DIR%;%PYTHONPATH%"
    python "!test_script_path_win!" %commessa% %modello% "!test_images_path!" "!output_path!" "!model_path!"
)

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di testing sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause
