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

REM --- Chiamata allo script Python per la selezione interattiva del modello ---
for /f "delims=" %%i in ('python "!config_script!" parse_yaml') do set "parser_script=%%i"
set "modello="
set "model_type="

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
	echo.
	echo Utente ha annullato la selezione o si e' verificato un errore.
	echo Script terminato.
	echo.
    pause
    exit /b
)

REM --- Definizione dei percorsi dinamicamente ---
for /f "delims=" %%a in ('python "!config_script!" artifacts') do set "artifacts_root=%%a"

REM --- Gestione della cartella di test ---
for /f "delims=" %%d in ('python "!config_script!" data') do set "data_root=%%d"
set "test_folder_path=!artifacts_root!/%commessa%/%modello%/test_folder"
set "tmp_split_val_path=!data_root!/%commessa%/%modello%/tmp_split/val"

REM Converto i percorsi in formato Windows per i comandi `if exist` e `xcopy`
set "test_folder_path_win=!test_folder_path:/=\!"
set "tmp_split_val_path_win=!tmp_split_val_path:/=\!"

if /I "!model_type!"=="anomaly_detection" (
    echo [INFO] Anomaly detection rilevata. I percorsi verranno letti dal file config.yaml.
) else (
    if not exist "!test_folder_path_win!\" (
        echo Cartella di test non trovata. Verifico la presenza di dati temporanei...
        if exist "!tmp_split_val_path_win!\" (
            echo Trovata la cartella 'tmp_split/val'. Copio i dati in 'test_folder'.
            xcopy "!tmp_split_val_path_win!\" "!test_folder_path_win!\" /E /I /Y /Q
            if errorlevel 1 (
                echo ERRORE: Si e' verificato un problema durante la copia dei file.
                pause
                exit /b
            )
            echo Copia completata.
        ) else (
            echo ATTENZIONE: La cartella '!tmp_split_val_path_win!' non esiste.
            echo Impossibile creare automaticamente la cartella di test.
            pause
        )
    ) else (
        echo La cartella di test '!test_folder_path_win!' esiste gia'. Lo script prosegue.
    )
)
echo.
set "test_script_key=%model_type%_test"
for /f "delims=" %%i in ('python "!config_script!" !test_script_key!') do set "test_script_path=%%i"
set "test_script_path_win=!test_script_path:/=\!"

set "test_images_path=!artifacts_root!/%commessa%/%modello%/test_folder"
set "output_path=!artifacts_root!/%commessa%/%modello%/output"
set "model_path=!artifacts_root!/%commessa%/%modello%/models"

set "conf_arg="
set "input_size_arg="
echo.
echo Inserisci la confidence/threshold (0-1) o premi Invio per usare i default:
set /p conf_input=
if defined conf_input (
    if /I "%model_type%"=="object_detection" set "conf_arg=--conf-thres %conf_input%"
    if /I "%model_type%"=="yolov5_segmentation" set "conf_arg=--conf-thres %conf_input%"
    if /I "%model_type%"=="classification" set "conf_arg=--threshold %conf_input%"
    if /I "%model_type%"=="segmentation" set "conf_arg=--threshold %conf_input%"
    if /I "%model_type%"=="anomaly_detection" set "conf_arg=--threshold %conf_input%"
)

if /I "%model_type%"=="segmentation" (
    echo.
    echo Inserisci la input size per l'inferenza nel formato H W ^(es. 1024 1024^) o premi Invio per usare quella di default del modello:
    set /p input_size_input=
    if defined input_size_input (
        set "input_size_arg=--input-size !input_size_input!"
    )
)


if not exist "!test_script_path_win!" (
    echo ERRORE: Script di test non trovato: !test_script_path_win!
    pause
    exit /b
)
echo.

echo --- RIEPILOGO ---
echo.
echo  Commessa:         %commessa%
echo  Modello:          %modello%
echo  Tipo:             %model_type%
echo  Script Testing:   !test_script_path_win!
echo  Immagini di Test: !test_images_path!
echo  Cartella di Output: !output_path!
echo  Cartella Modello: !model_path!
echo.
echo -----------------
echo.

set "env_to_activate=%model_type%"
if defined model_env set "env_to_activate=%model_env%"
if "%env_to_activate%"=="yolov5_segmentation" set "env_to_activate=object_detection"

echo Attivazione dell'ambiente Conda: '%env_to_activate%'

REM Tentativo robusto di attivazione conda: usa CONDA_EXE se disponibile
set "__conda_activated__=0"
if defined CONDA_EXE (
    for %%A in ("%CONDA_EXE%") do set "__conda_bat__=%%~dpAconda.bat"
    if exist "%__conda_bat__%" (
        call "%__conda_bat__%" activate %env_to_activate%
        if not errorlevel 1 set "__conda_activated__=1"
    )
)
if "%__conda_activated__%"=="0" (
    call conda activate %env_to_activate%
)
if errorlevel 1 (
    echo ERRORE: Impossibile attivare l'ambiente Conda '%env_to_activate%'.
    pause
    exit /b
)
echo Ambiente Conda attivato.
pause
echo.
echo Esecuzione dello script di testing...
echo.

REM Assicura che Python possa importare i moduli in scripts/
for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
set "PYTHONPATH=%SCRIPTS_DIR%;%PYTHONPATH%"

if defined conf_arg (
    python "!test_script_path_win!" %commessa% %modello% "!test_images_path!" "!output_path!" "!model_path!" !conf_arg! !input_size_arg!
) else (
    python "!test_script_path_win!" %commessa% %modello% "!test_images_path!" "!output_path!" "!model_path!" !input_size_arg!
)

echo.

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di testing sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause
