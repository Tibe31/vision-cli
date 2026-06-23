@echo off
setlocal enabledelayedexpansion

REM --- Script per l'esportazione di modelli in formato OpenVINO ---
REM --- Richiesta Input Utente ---
echo Inserisci il nome della commessa (es. 1230):
set /p commessa=
if not defined commessa (
    echo Errore: Nessuna commessa inserita. Script terminato.
    pause
    exit /b
)

REM --- Percorso allo script Python ---
set "export_script_path_py=%~dp0..\openvino\export_openvino_model.py"

REM --- Fase 1: Selezione del modello ---
for /f "tokens=1" %%a in ('python "!export_script_path_py!" !commessa! --stage select_modello') do (
    set "modello=%%a"
)

if not defined modello (
    echo.
    echo Utente ha annullato la selezione o si e' verificato un errore.
    echo Script terminato.
	echo.
    pause
    exit /b
)

echo.
REM --- Attivazione Ambiente Conda ---
echo --- Riepilogo ---
echo.
echo  Commessa:     %commessa%
echo  Modello:      !modello!
echo.
echo -----------------
echo.

echo Attivazione dell'ambiente Conda: 'openvino_env'...

REM Tentativo robusto di attivazione conda
set "__conda_activated__=0"
if defined CONDA_EXE (
    for %%A in ("%CONDA_EXE%") do set "__conda_bat__=%%~dpAconda.bat"
    if exist "!__conda_bat__!" (
        call "!__conda_bat__!" activate openvino_env
        if not errorlevel 1 set "__conda_activated__=1"
    )
)
if "%__conda_activated__%"=="0" (
    call conda activate openvino_env
)

if errorlevel 1 (
    echo ERRORE: Impossibile attivare l'ambiente Conda 'openvino_env'.
    pause
    exit /b
)

echo Ambiente Conda attivato.
pause


REM --- Fase 2: Esecuzione dell'esportazione ---
echo.
echo Esecuzione dello script di esportazione in OpenVINO...

REM Assicura che Python possa importare i moduli in scripts/
for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
set "PYTHONPATH=!SCRIPTS_DIR!;%PYTHONPATH%"

for /f "tokens=1,2 delims=;" %%a in ('python "!export_script_path_py!" %commessa% !modello! --stage select_and_export_openvino') do (
    set "openvino_model_path=%%a"
    set "onnx_model_name=%%b"
)

if not defined openvino_model_path (
    echo.
    echo ATTENZIONE: Lo script di esportazione non ha restituito un percorso valido.
    pause
    exit /b
)

echo.
echo --- Esportazione OpenVINO completata. Modello esportato in: !openvino_model_path!
echo.

REM --- Fase 3: Quantizzazione del modello ---
echo.
echo --- Inizio Quantizzazione Modello ---
echo.

echo Attivazione dell'ambiente Conda: 'openvino_quant'...
call conda activate openvino_quant
if errorlevel 1 (
    echo ERRORE: Impossibile attivare l'ambiente Conda 'openvino_quant'.
    pause
    exit /b
)

set "quant_script_path=%~dp0..\openvino\quant_openvino.py"
REM --- Logica di ricerca dataset di validazione (non vuoto) ---
for /f "delims=" %%d in ('python "%~dp0..\config_paths.py" data') do set "data_root=%%d"
for /f "delims=" %%a in ('python "%~dp0..\config_paths.py" artifacts') do set "artifacts_root=%%a"

set "val_dataset_path="
set "val_path_1=!data_root!\%commessa%\!modello!\dataset\val"
set "val_path_2=!data_root!\%commessa%\!modello!\tmp_split\val"

echo Info: Controllo per il dataset di validazione...

REM Controlla il primo percorso
if exist "!val_path_1!\" (
    dir /a /b "!val_path_1!" | findstr . >nul
    if not errorlevel 1 (
        set "val_dataset_path=!val_path_1!"
        echo Info: Trovato dataset di validazione non vuoto in: !val_dataset_path!
    )
)

REM Se il primo percorso non e' stato usato, controlla il secondo
if not defined val_dataset_path (
    if exist "!val_path_2!\" (
        dir /a /b "!val_path_2!" | findstr . >nul
        if not errorlevel 1 (
            set "val_dataset_path=!val_path_2!"
            echo Info: Trovato dataset di validazione non vuoto in: !val_dataset_path!
        )
    )
)

set "quantized_output_dir=!artifacts_root!/%commessa%/!modello!/quantized_models/!onnx_model_name!"


python "!quant_script_path!" --model "!openvino_model_path!" --val_dataset "!val_dataset_path!" --output_dir "!quantized_output_dir!" --model_name "!onnx_model_name!"

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di quantizzazione sembra essere terminato con un errore.
    pause
)

call conda deactivate

echo.
echo --- Processo terminato ---
pause
