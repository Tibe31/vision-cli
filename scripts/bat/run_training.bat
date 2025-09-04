@echo off
setlocal enabledelayedexpansion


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
set "parser_script=C:/AI_projects/ai-engine/scripts/parse_yaml.py"
set "modello="
set "model_type="
set "model_env="

if not exist "%parser_script%" (
    echo ERRORE: Script parser non trovato: %parser_script%
    pause
    exit /b
)

echo.
FOR /F "tokens=1,2,3" %%i IN ('python "%parser_script%" %commessa%') DO (
    set "modello=%%i"
    set "model_type=%%j"
    set "model_env=%%k"
)

if not defined model_type (
    echo ERRORE: Impossibile trovare le informazioni per commessa '%commessa%' e modello '%modello%'.
    echo Controlla che i nomi siano corretti e che il file ml_pipeline.yaml sia valido.
    echo Potrebbe anche mancare la libreria 'PyYAML'. Eseguire: pip install PyYAML
    pause
    exit /b
)

REM --- Esecuzione del Training ---
if /I "%model_type%" == "anomaly_detection" (
    set "train_script_path=C:\AI_projects\ai-engine\scripts\anomaly_detection\tools\train.py"
) else (
    set "train_script_path=C:\AI_projects\ai-engine\scripts\%model_type%\train.py"
)

if not exist "%train_script_path%" (
    echo ERRORE: Script di training non trovato: %train_script_path%
    pause
    exit /b
)

echo --- RIEPILOGO ---
echo.

echo  Commessa:         %commessa%
echo  Modello:          %modello%
echo  Tipo:             %model_type%
echo  Ambiente Conda:   %model_env%
echo  Script Training:  %train_script_path%
echo.
echo -----------------
echo.

echo Attivazione dell\'ambiente Conda: '%model_env%'

call conda activate %model_env%

if errorlevel 1 (
    echo ERRORE: Impossibile attivare l\'ambiente Conda '%model_env%'.
    pause
    exit /b
)

echo Ambiente Conda attivato.

REM --- Configurazione dinamica dei percorsi nel file YAML ---
echo.
echo Aggiornamento dinamico dei percorsi nel file config.yaml...
set "config_script=C:/AI_projects/ai-engine/scripts/configure_paths.py"
python "%config_script%" %commessa% %modello% %model_type%
if errorlevel 1 (
    echo ERRORE: Impossibile configurare i percorsi nel file YAML.
    pause
    exit /b
)

pause

echo.

echo Esecuzione dello script di training...

echo.

if /I "%model_type%" == "anomaly_detection" (
    set "config_path=C:\AI_projects\ai-data\data\%commessa%\%modello%\config.yaml"
    set "new_path=C:/AI_projects/ai-data/artifacts/%commessa%/%modello%"
    set "py_config_path=!config_path:\=/!"
    set "py_new_path=!new_path:\=/!"
    echo Aggiornamento del file di configurazione: !config_path!
    python -c "from omegaconf import OmegaConf; conf = OmegaConf.load('!py_config_path!'); conf.project.path = '!py_new_path!'; OmegaConf.save(config=conf, f='!py_config_path!')"
    echo Avvio del training...
    python "%train_script_path%" --config "!config_path!"

) else (
    python "%train_script_path%" %commessa% %modello%
)

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di training sembra essere terminato con un errore.
    pause
)

echo.

echo --- Processo terminato ---
pause