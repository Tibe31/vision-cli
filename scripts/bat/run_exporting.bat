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

REM --- Mostra i modelli disponibili ---
python "C:/AI_projects/ai-engine/scripts/parse_yaml.py" %commessa%

echo.

echo Inserisci il nome del modello (es. st1):
set /p modello=
if not defined modello (
    echo Errore: Nessun modello inserito. Script terminato.
    pause
    exit /b
)

REM --- Chiamata al parser Python per ottenere type e env ---
set "parser_script=C:/AI_projects/ai-engine/scripts/parse_yaml.py"
set "model_type="
set "model_env="

if not exist "%parser_script%" (
    echo ERRORE: Script parser non trovato: %parser_script%
    pause
    exit /b
)

FOR /F "tokens=1,2" %%i IN ('python "%parser_script%" %commessa% %modello%') DO (
    set "model_type=%%i"
    set "model_env=%%j"
)

if not defined model_type (
    echo ERRORE: Impossibile trovare le informazioni per commessa '%commessa%' e modello '%modello%'.
    echo Controlla che i nomi siano corretti e che il file ml_pipeline.yaml sia valido.
    pause
    exit /b
)

echo --- RIEPILOGO ESPORTAZIONE ---
echo.
echo  Commessa:         %commessa%
echo  Modello:          %modello%
echo  Tipo:             %model_type%
echo  Ambiente Conda:   %model_env%
echo.
echo ---------------------------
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
echo Esecuzione dello script di esportazione...
echo.

if /I "%model_type%"=="segmentation" (
    set "config_path=C:/AI_projects/ai-data/data/%commessa%/%modello%/config.yaml"
    set "output_dir=C:/AI_projects/ai-data/artifacts/%commessa%/%modello%/onnx"
    python "C:/AI_projects/ai-engine/scripts/segmentation/onnx/convert_to_onnx.py" --config "!config_path!" --output_dir "!output_dir!"
) else (
    echo L'esportazione per il tipo di modello '%model_type%' non e' ancora implementata.
)

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di esportazione sembra essere terminato con un errore.
    pause
)


echo.
echo --- Processo terminato ---
pause
