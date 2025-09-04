@echo off
setlocal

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
    pause
    exit /b
)

REM --- Definizione dei percorsi generici ---
set "test_script_path=C:/AI_projects/ai-engine/scripts/%model_type%/test.py"
set "test_images_path=C:/AI_projects/ai-data/artifacts/%commessa%/%modello%/test_folder"
set "output_path=C:/AI_projects/ai-data/artifacts/%commessa%/%modello%/output"
set "model_path=C:/AI_projects/ai-data/artifacts/%commessa%/%modello%/models"

REM Per anomaly_detection usa gli script nella cartella tools/
if /I "%model_type%"=="anomaly_detection" (
    set "test_script_path=C:/AI_projects/ai-engine/scripts/anomaly_detection/tools/test.py"
)

if not exist "%test_script_path%" (
    echo ERRORE: Script di test non trovato: %test_script_path%
    pause
    exit /b
)

echo --- RIEPILOGO ---
echo.
echo  Commessa:         %commessa%
echo  Modello:          %modello%
echo  Tipo:             %model_type%
echo  Ambiente Conda:   %model_env%
echo  Script Testing:   %test_script_path%
echo  Immagini di Test: %test_images_path%
echo  Cartella di Output: %output_path%
echo  Cartella Modello: %model_path%
echo.
echo -----------------
echo.

echo Attivazione dell'ambiente Conda: '%model_env%'
call conda activate %model_env%
if errorlevel 1 (
    echo ERRORE: Impossibile attivare l'ambiente Conda '%model_env%'.
    pause
    exit /b
)
echo Ambiente Conda attivato.
pause
echo.
echo Esecuzione dello script di testing...
echo.

if /I "%model_type%"=="anomaly_detection" (
    set "config_path=C:\AI_projects\ai-data\data\%commessa%\%modello%\config.yaml"
    if not exist "%config_path%" (
        echo ERRORE: File di configurazione non trovato: %config_path%
        pause
        exit /b
    )
    echo Utilizzo config: %config_path%
    python "%test_script_path%" --config "%config_path%"
) else (
    python "%test_script_path%" %commessa% %modello% "%test_images_path%" "%output_path%" "%model_path%"
)

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di testing sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause
