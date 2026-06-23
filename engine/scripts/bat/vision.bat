@echo off
setlocal enabledelayedexpansion

@echo off
color 07

REM --- Sezione di controllo e installazione degli ambienti ---
:check_envs
cls
echo ==========================================================


echo  Verifica preliminare degli ambienti virtuali Anaconda richiesti...
echo ==========================================================
echo.

set "envs_to_check=classification object_detection segmentation anomaly_detection mask_painter labelimg tests openvino_env openvino_quant preprocessing"
set "missing_envs="

for %%e in (%envs_to_check%) do (
    echo Verifico l'ambiente: %%e
    conda env list | findstr /B /C:"%%e " >nul
    if errorlevel 1 (
        set "missing_envs=!missing_envs! %%e"
    )
)

if defined missing_envs (
    echo.
    echo.
    echo =====================================================================
    echo  ATTENZIONE: Alcuni ambienti Conda necessari non sono installati.
    echo  Ambienti mancanti:!missing_envs!
    echo =====================================================================
    echo.
    echo Si procedera' ora con l'installazione guidata.
    echo L'operazione potrebbe richiedere diversi minuti.
    echo.
    pause
    goto install_missing_envs
) else (
    echo.
    echo Tutti gli ambienti necessari sono presenti.
    echo Avvio dell'applicazione...
    timeout /t 2 /nobreak >nul
    goto menu
)


:install_missing_envs
cls
echo ==========================================================


echo  Installazione Ambienti Conda Mancanti
echo ==========================================================
echo.

for %%e in (!missing_envs!) do (
    if "%%e"=="classification" (
        echo.
        echo --- Installazione dell'ambiente 'classification' ---
        call conda env create -f "%~dp0..\..\envs\classification.yml"
    )
    if "%%e"=="object_detection" (
        echo.
        echo --- Installazione dell'ambiente 'object_detection' ---
        call conda env create -f "%~dp0..\..\envs\object_detection.yml"
    )
    if "%%e"=="segmentation" (
        echo.
        echo --- Installazione dell'ambiente 'segmentation' ---
        call conda env create -f "%~dp0..\..\envs\segmentation.yml"
    )
    if "%%e"=="anomaly_detection" (
        echo.
        echo --- Installazione dell'ambiente 'anomaly_detection' ---
        call conda env create -f "%~dp0..\..\envs\anomaly_detection.yml"
    )
    if "%%e"=="mask_painter" (
        echo.
        echo --- Installazione dell'ambiente 'mask_painter' ---
        call conda env create -f "%~dp0..\..\envs\mask_painter.yml"
    )
    if "%%e"=="labelimg" (
        echo.
        echo --- Installazione dell'ambiente 'labelimg' ---
        call conda env create -f "%~dp0..\..\envs\labelimg.yml"
    )
    if "%%e"=="tests" (
        echo.
        echo --- Installazione dell'ambiente 'tests' ---
        call conda env create -f "%~dp0..\..\envs\tests.yml"
    )
    if "%%e"=="openvino_env" (
        echo.
        echo --- Installazione dell'ambiente 'openvino_env' ---
        call conda env create -f "%~dp0..\..\envs\openvino_env.yml"
    )
    if "%%e"=="openvino_quant" (
        echo.
        echo --- Installazione dell'ambiente 'openvino_quant' ---
        call conda env create -f "%~dp0..\..\envs\openvino_quant.yml"
    )
    if "%%e"=="preprocessing" (
        echo.
        echo --- Installazione dell'ambiente 'preprocessing' ---
        call conda env create -f "%~dp0..\..\envs\preprocessing.yml"
    )
)

echo.

echo ==========================================================


echo  Installazione completata.
echo ==========================================================
echo.

echo Premi un tasto per continuare e avviare il menu principale...
pause >nul
goto menu

REM --- Fine sezione di controllo ---

@echo off
:menu
cls

REM --- Abilita sequenze ANSI (Windows 10/11) ---
for /F %%A in ('echo prompt $E ^| cmd') do set "ESC=%%A"

REM --- Stampa "VISION" in blu ---
python -c "import pyfiglet; print('\033[94m' + pyfiglet.figlet_format('VISION').rstrip())"

REM --- Stampa "Vision CLI - Computer Vision Platform" in rosso ---
python -c "print('\033[91m        Vision CLI - Computer Vision Platform\033[0m')"

REM --- Reset colore (torna a bianco) ---
echo %ESC%[0m

echo.
echo ===============================================
echo  Scegli un task da eseguire:
echo ===============================================
echo  [93m1. Crea Nuovo Progetto[0m
echo  [93m2. Preprocessing immagini[0m
echo  [93m3. Train[0m
echo  [93m4. Test[0m
echo  [93m5. Labeling dei dati[0m
echo  [93m6. Esporta Modello in ONNX[0m
echo  [93m7. Esporta Modello in Formato Openvino[0m
echo  [93m8. Salva Modifiche Dati (DVC)[0m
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
    python %~dp0..\create_project.py !commessa! !modello! !model_type!
    echo.

    echo Aggiunta della nuova commessa a DVC...
    call conda activate dvc
    if errorlevel 1 (
        echo ERRORE: Impossibile attivare l'ambiente Conda 'dvc'.
        goto end
    )
    for /f "delims=" %%r in ('python "%~dp0..\config_paths.py" ai_data_root') do set "dvc_data_root=%%r"
    pushd "!dvc_data_root!"
    python %~dp0..\dvc_add_safe.py data/!commessa!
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
    echo Disattivazione ambiente Conda...
    call conda deactivate
    echo.
    echo Premi un tasto per aprire la cartella del progetto e tornare al menu principale...
    pause
    for /f "delims=" %%d in ('python "%~dp0..\config_paths.py" data') do set "data_root=%%d"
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
    echo Attivazione dell'ambiente Conda: 'dvc'
    call conda activate dvc
    if errorlevel 1 (
        echo ERRORE: Impossibile attivare l'ambiente Conda 'dvc'.
        goto end
    )
    pushd "%~dp0..\..\"
    python scripts\dvc_manager.py
    popd
    call conda deactivate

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
    echo Attivazione dell'ambiente Conda: 'labelimg'
    call conda activate labelimg
    if errorlevel 1 (
        echo ERRORE: Impossibile attivare l'ambiente Conda 'labelimg'.
        goto end
    )
    python "%~dp0..\launch_labelimg.py"
    call conda deactivate
    goto menu
)

if "!labeling_choice!"=="2" (
    echo Attivazione dell'ambiente Conda: 'mask_painter'
    call conda activate mask_painter
    if errorlevel 1 (
        echo ERRORE: Impossibile attivare l'ambiente Conda 'mask_painter'.
        echo Verificare che l'ambiente sia installato correttamente.
        pause
        goto menu
    )
    pushd "%~dp0..\tools\mask-painter"
    python main.py
    popd
    call conda deactivate
    goto menu
)

echo Scelta non valida. Riprova.
pause
goto labeling_menu

:end
echo.
call conda deactivate >nul 2>&1
echo Script terminato.
