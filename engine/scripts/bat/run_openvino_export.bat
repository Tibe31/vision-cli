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
set "export_script_path_py=%~dp0..\openvino_export\export_openvino_model.py"

REM --- Fase 1: Selezione del modello (env di orchestrazione) ---
for /f "tokens=1" %%a in ('"%ORCH_PY%" "!export_script_path_py!" !commessa! --stage select_modello') do (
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
echo --- Riepilogo ---
echo.
echo  Commessa:     %commessa%
echo  Modello:      !modello!
echo.
echo -----------------
echo.

REM --- Fase 2: Esportazione in OpenVINO (ambiente uv 'openvino_env') ---
echo Preparazione ambiente uv: 'openvino_env'...
call "%~dp0_resolve_py.bat" openvino_env
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv 'openvino_env'.
    pause
    exit /b 1
)
set "OV_PY=%RESOLVED_PY%"
echo Ambiente pronto.
pause

echo.
echo Esecuzione dello script di esportazione in OpenVINO...

REM Assicura che Python possa importare i moduli in scripts/
for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
set "PYTHONPATH=!SCRIPTS_DIR!;%PYTHONPATH%"

for /f "tokens=1,2 delims=;" %%a in ('"%OV_PY%" "!export_script_path_py!" %commessa% !modello! --stage select_and_export_openvino') do (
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

REM --- Fase 3: Quantizzazione del modello (ambiente uv 'openvino_quant') ---
echo.
echo --- Inizio Quantizzazione Modello ---
echo.

echo Preparazione ambiente uv: 'openvino_quant'...
call "%~dp0_resolve_py.bat" openvino_quant
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv 'openvino_quant'.
    pause
    exit /b 1
)
set "QUANT_PY=%RESOLVED_PY%"

set "quant_script_path=%~dp0..\openvino_export\quant_openvino.py"
REM --- Logica di ricerca dataset di validazione (non vuoto) ---
for /f "delims=" %%d in ('"%ORCH_PY%" "%~dp0..\config_paths.py" data') do set "data_root=%%d"
for /f "delims=" %%a in ('"%ORCH_PY%" "%~dp0..\config_paths.py" artifacts') do set "artifacts_root=%%a"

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


"%QUANT_PY%" "!quant_script_path!" --model "!openvino_model_path!" --val_dataset "!val_dataset_path!" --output_dir "!quantized_output_dir!" --model_name "!onnx_model_name!"

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di quantizzazione sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause
