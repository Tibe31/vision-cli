@echo off
setlocal enabledelayedexpansion

:menu
cls
python -c "import pyfiglet; print(pyfiglet.figlet_format('ARTIFACT').rstrip())"
python -c "print('        Imago Deep Learning Platform')"

echo.
echo.
echo ===============================================
echo  Scegli uno script da eseguire:
echo ===============================================
echo.
echo  1. Train
echo  2. Test
echo  3. Crea Nuovo Progetto
echo  4. Salva Modifiche Dati (DVC)
echo  5. Etichetta Dati (Labeling)
echo  6. setup ambienti virtuali
echo ===============================================

set /p choice="Digita il numero dell'opzione (1-6): "

if "%choice%"=="1" (
    call "%~dp0run_training.bat"
    goto menu
)
if "%choice%"=="2" (
    call "%~dp0run_testing.bat"
    goto menu
)
if "%choice%"=="3" (
    cls
    echo --- Creazione Nuovo Progetto ---
    set /p commessa="Numero della nuova commessa: "
    set /p modello="Nome del nuovo modello: "
    echo.
    echo Scegli il tipo di algoritmo:
    echo   1. classification
    echo   2. object_detection
    echo   3. segmentation
    echo   4. anomaly_detection
    set /p algo_choice="Inserisci il numero (1-4): "

    if "!algo_choice!"=="1" set model_type=classification
    if "!algo_choice!"=="2" set model_type=object_detection
    if "!algo_choice!"=="3" set model_type=segmentation
    if "!algo_choice!"=="4" set model_type=anomaly_detection

    if not defined model_type (
        echo Scelta non valida.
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
    pushd ai-data
    python %~dp0..\dvc_add_safe.py data/!commessa!
    popd
    echo.
    echo Commessa !commessa! aggiunta a DVC con successo.
    echo Ora puoi procedere a popolare la cartella dataset con le immagini del progetto.
    echo.
    echo Disattivazione ambiente Conda...
    call conda deactivate

    echo Premi un tasto per tornare al menu principale...
    pause >nul
    goto menu
)
if "%choice%"=="4" (
    echo Attivazione dell'ambiente Conda: 'dvc'
    call conda activate dvc
    if errorlevel 1 (
        echo ERRORE: Impossibile attivare l'ambiente Conda 'dvc'.
        goto end
    )
    pushd "%~dp0..\.."
    python scripts\dvc_manager.py
    popd
    call conda deactivate
    goto menu
)

if "%choice%"=="5" (
    echo Attivazione dell'ambiente Conda: 'labelimg'
    call conda activate labelimg
    if errorlevel 1 (
        echo ERRORE: Impossibile attivare l'ambiente Conda 'labelimg'.
        goto end
    )
    call labelimg
    call conda deactivate
    goto menu
)
if "%choice%"=="6" (
    cls
    echo --- Setup Iniziale Ambienti Virtuali ---
    echo.
    echo Scegli l'ambiente da creare:
    echo   1. classification
    echo   2. object_detection
    echo   3. segmentation
    echo   4. anomaly_detection
    set /p env_choice="Inserisci il numero (1-4): "

    if "!env_choice!"=="1" (
        call conda env create -f "%~dp0..\..\envs\classification.yml"
    ) else if "!env_choice!"=="2" (
        call conda env create -f "%~dp0..\..\envs\object_detection.yml"
    ) else if "!env_choice!"=="3" (
        call conda env create -f "%~dp0..\..\envs\segmentation.yml"
    ) else if "!env_choice!"=="4" (
        call conda env create -f "%~dp0..\..\envs\anomaly_detection.yml"
    ) else (
        echo Scelta non valida.
    )
    echo.
    echo Premi un tasto per tornare al menu principale...
    pause >nul
    goto menu
)

echo Scelta non valida. Riprova.
pause
goto menu

:end
echo.
call conda deactivate >nul 2>&1
echo Script terminato.
