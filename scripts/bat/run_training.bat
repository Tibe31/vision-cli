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
if not exist "!parser_script!" (
    echo ERRORE: Script parser non trovato: !parser_script!
    pause
    exit /b
)

REM --- Esecuzione dello script Python per impostare le variabili d'ambiente ---
set "temp_vars_file=%TEMP%\artifact_run_vars.bat"
python "!parser_script!" %commessa% | findstr /B /I "set " > "!temp_vars_file!"
call "!temp_vars_file!"
del "!temp_vars_file!"

if not defined modello (
    echo ERRORE: Impossibile trovare le informazioni per commessa '%commessa%' e modello '%modello%'.
    echo Controlla che i nomi siano corretti e che il file ml_pipeline.yaml sia valido.
    echo Potrebbe anche mancare la libreria 'PyYAML'. Eseguire: pip install PyYAML
    pause
    exit /b
)

REM --- Esecuzione del Training ---
set "train_script_key=%model_type%_train"
for /f "delims=" %%i in ('python "!config_script!" !train_script_key!') do set "train_script_path=%%i"

REM Normalizza il percorso agli slash di Windows per i controlli di esistenza
set "train_script_path_win=!train_script_path:/=\!"

if not exist "!train_script_path_win!" (
    echo ATTENZIONE: Script di training non trovato per il tipo !model_type! (!train_script_path_win!)
)

echo --- RIEPILOGO ---
echo.

echo  Commessa:         %commessa%
echo  Modello:          !modello!
echo  Tipo:             !model_type!
echo  Ambiente Conda:   !model_env!
echo  Script Training:  !train_script_path_win!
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

REM --- Configurazione dinamica dei percorsi nel file YAML ---
echo.
echo Aggiornamento dinamico dei percorsi nel file config.yaml...
for /f "delims=" %%i in ('python "!config_script!" update_model_config') do set "configure_paths_script=%%i"
python "!configure_paths_script!" %commessa% !modello! !model_type!
if errorlevel 1 (
    echo ERRORE: Impossibile configurare i percorsi nel file YAML.
    pause
    exit /b
)

pause
echo.

echo Esecuzione dello script di training...

echo.

REM Assicura che Python possa importare i moduli in scripts/ (es. config_paths.py)
for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
set "PYTHONPATH=%SCRIPTS_DIR%;%PYTHONPATH%"

if /I "!model_type!" == "anomaly_detection" (
    for /f "delims=" %%d in ('python "!config_script!" data') do set "data_root=%%d"
    for /f "delims=" %%a in ('python "!config_script!" artifacts') do set "artifacts_root=%%a"

    set "config_path=!data_root!/%commessa%/%modello%/config.yaml"
    set "new_path=!artifacts_root!/%commessa%/%modello%"
    
    set "py_config_path=!config_path:\=/!"
    set "py_new_path=!new_path:\=/!"

    echo Aggiornamento del file di configurazione: !config_path!
    python -c "from omegaconf import OmegaConf; conf = OmegaConf.load('!py_config_path!'); conf.project.path = '!py_new_path!'; OmegaConf.save(config=conf, f='!py_config_path!')"
    echo Avvio del training...
    python "!train_script_path!" --config "!config_path!"

) else (
    python "!train_script_path_win!" %commessa% !modello!
)

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di training sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause