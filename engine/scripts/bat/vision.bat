@echo off
setlocal enabledelayedexpansion
color 07

REM ============================================================================
REM  Vision CLI — main launcher (uv-based).
REM  Environments are provisioned on demand by uv (see _resolve_py.bat); there
REM  is no Conda dependency. The first run of each task triggers `uv sync`.
REM ============================================================================

:check_uv
where uv >nul 2>&1
if errorlevel 1 (
    echo =====================================================================
    echo  ERRORE: 'uv' non e' installato o non e' nel PATH.
    echo  Installa uv da https://docs.astral.sh/uv/ e riavvia questo script.
    echo =====================================================================
    pause
    exit /b 1
)

REM --- Ambiente uv di orchestrazione (path resolving, parsing YAML, DVC) ---
call "%~dp0_resolve_py.bat" engine
if not defined RESOLVED_PY (
    echo ERRORE: impossibile preparare l'ambiente uv 'engine'.
    pause
    exit /b 1
)
set "ORCH_PY=%RESOLVED_PY%"

REM Espone gli eseguibili dell'ambiente engine (es. dvc) sul PATH della sessione.
for %%d in ("%ORCH_PY%") do set "ORCH_SCRIPTS=%%~dpd"
set "PATH=%ORCH_SCRIPTS%;%PATH%"

goto menu

@echo off
:menu
cls

REM --- Abilita sequenze ANSI (Windows 10/11) ---
for /F %%A in ('echo prompt $E ^| cmd') do set "ESC=%%A"

REM --- Stampa "VISION" in blu ---
"%ORCH_PY%" -c "import pyfiglet; print('\033[94m' + pyfiglet.figlet_format('VISION').rstrip())"

REM --- Stampa "Vision CLI - Computer Vision Platform" in rosso ---
"%ORCH_PY%" -c "print('\033[91m        Vision CLI - Computer Vision Platform\033[0m')"

REM --- Reset colore (torna a bianco) ---
echo %ESC%[0m

echo.
echo ===============================================
echo  Scegli un task da eseguire:
echo ===============================================
echo  [93m1. Crea Nuovo Progetto[0m
echo  [93m2. Preprocessing immagini[0m
echo  [93m3. Train[0m
echo  [93m4. Test[0m
echo  [93m5. Labeling dei dati[0m
echo  [93m6. Esporta Modello in ONNX[0m
echo  [93m7. Esporta Modello in Formato Openvino[0m
echo  [93m8. Salva Modifiche Dati (DVC)[0m
echo ===============================================

set /p choice="Digita il numero dell'opzione (1-8): "
if "%choice%"=="1" goto choice_1
if "%choice%"=="2" goto choice_preprocessing
if "%choice%"=="3" goto choice_2
if "%choice%"=="4" goto choice_3
if "%choice%"=="5" goto choice_4
if "%choice%"=="6" goto choice_5
if "%choice%"=="7" goto choice_6
if "%choice%"=="8" goto choice_7
goto choice_invalid

:choice_preprocessing
    call "%~dp0..\tools\preprocessing-tool.bat"
    goto menu

:choice_1
    cls
    echo --- Creazione Nuovo Progetto ---
    set "algo_choice="
    set "seg_choice="
    set "model_type="
    set /p commessa="Numero della nuova commessa: "
    if "!commessa!"=="" (
        echo.
        echo [ERRORE] Il numero della commessa non puo essere vuoto.
        echo.
        pause
        goto menu
    )
    set /p modello="Nome del nuovo modello: "
    if "!modello!"=="" (
        echo.
        echo [ERRORE] Il nome del modello non puo essere vuoto.
        echo.
        pause
        goto menu
    )
    echo.
    echo Scegli il tipo di algoritmo:
    echo   1. Classification
    echo   2. Object_detection
    echo   3. Segmentation
    echo   4. Anomaly_detection
    set /p algo_choice="Inserisci il numero (1-4): "

    if "!algo_choice!"=="1" set model_type=classification
    if "!algo_choice!"=="2" set model_type=object_detection
    if "!algo_choice!"=="3" (
        echo.
        echo Scegli il tipo di Segmentation:
        echo   1. Instance Segmentation ^(Standard^)
        echo   2. YOLOv5 Segmentation
        set /p seg_choice="Inserisci il numero (1-2): "
        if "!seg_choice!"=="1" set model_type=segmentation
        if "!seg_choice!"=="2" set model_type=yolov5_segmentation
        if not defined model_type (
            echo.
            echo [ERRORE] Scelta segmentation non valida.
            echo.
            pause
            goto menu
        )
    )
    if "!algo_choice!"=="4" set model_type=anomaly_detection

    if not defined model_type (
        echo.
        echo [ERRORE] Scelta non valida.
        echo.
        pause
        goto menu
    )

    echo.
    echo Creazione della struttura del progetto...
    "%ORCH_PY%" %~dp0..\create_project.py !commessa! !modello! !model_type!
    echo.

    echo Aggiunta della nuova commessa a DVC...
    for /f "delims=" %%r in ('"%ORCH_PY%" "%~dp0..\config_paths.py" ai_data_root') do set "dvc_data_root=%%r"
    pushd "!dvc_data_root!"
    "%ORCH_PY%" %~dp0..\dvc_add_safe.py data/!commessa!
    popd
    echo.
    echo Commessa !commessa! aggiunta a DVC con successo.
    echo.
    echo Verra ora aperta la cartella in cui dovranno essere posizionate le immagini per eseguire il training. Verificare di utilizzare le immagini con il corretto pre processing eseguito in Halcon.
    if "!model_type!"=="object_detection" (
        echo.
        echo posizionare i txt generati con il tool di labeling all'interno della cartella labels e le immagini con nomi corrispondenti all'interno della cartella images
    )
    if "!model_type!"=="yolov5_segmentation" (
        echo.
        echo posizionare i txt generati con il tool di labeling all'interno della cartella labels e le immagini con nomi corrispondenti all'interno della cartella images
    )
    if "!model_type!"=="segmentation" (
        echo.
        echo posizionare le maschere binarie generate con il tool di segmentazione all'interno della cartella masks e le immagini con nomi corrispondenti all'interno della cartella images
    )
    if "!model_type!"=="anomaly_detection" (
        echo.
        echo posizionare nella cartella train qualche decina di immagini NORMALI - esenti da difetti; nella cartella abnormal alcune immagini di DIFETTI; nella cartella test alcune immagini NORMALI
    )
    echo.
    echo Premi un tasto per aprire la cartella del progetto e tornare al menu principale...
    pause
    for /f "delims=" %%d in ('"%ORCH_PY%" "%~dp0..\config_paths.py" data') do set "data_root=%%d"
    set "temp_bat_file=%TEMP%\open_explorer_%RANDOM%.bat"
    echo explorer "!data_root!\!commessa!\!modello!\dataset" > "!temp_bat_file!"
    call "!temp_bat_file!"
    del "!temp_bat_file!"
    goto menu

:choice_2
    call "%~dp0run_training.bat"
    goto menu

:choice_3
    call "%~dp0run_testing.bat"
    goto menu

:choice_4
    goto labeling_menu

:choice_5
    call "%~dp0run_exporting.bat"
    goto menu

:choice_6
    call "%~dp0run_openvino_export.bat"
    goto menu

:choice_7
    echo Salvataggio modifiche dati con DVC...
    pushd "%~dp0..\..\"
    "%ORCH_PY%" scripts\dvc_manager.py
    popd

    echo Premi un tasto per tornare al menu principale...
    pause >nul
    goto menu

:choice_invalid
    echo Scelta non valida. Riprova.
    pause
    goto menu

:labeling_menu
cls
echo ===============================================
echo  Scegli il tipo di labeling:
echo ===============================================
echo.
echo  1. Object Detection (labelImg)
echo  2. Segmentation (Mask Painter)
echo.
set /p labeling_choice="Digita il numero dell'opzione (1-2) o premi Invio per annullare: "

if "%labeling_choice%"=="" goto menu

if "!labeling_choice!"=="1" (
    echo Preparazione ambiente uv: 'labelimg'...
    call "%~dp0_resolve_py.bat" labelimg
    if not defined RESOLVED_PY (
        echo ERRORE: impossibile preparare l'ambiente uv 'labelimg'.
        pause
        goto menu
    )
    "!RESOLVED_PY!" "%~dp0..\launch_labelimg.py"
    goto menu
)

if "!labeling_choice!"=="2" (
    echo Preparazione ambiente uv: 'mask_painter'...
    call "%~dp0_resolve_py.bat" mask_painter
    if not defined RESOLVED_PY (
        echo ERRORE: impossibile preparare l'ambiente uv 'mask_painter'.
        pause
        goto menu
    )
    pushd "%~dp0..\tools\mask-painter"
    "!RESOLVED_PY!" main.py
    popd
    goto menu
)

echo Scelta non valida. Riprova.
pause
goto labeling_menu

:end
echo.
echo Script terminato.
