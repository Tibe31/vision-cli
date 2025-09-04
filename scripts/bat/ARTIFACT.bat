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
echo ===============================================

set /p choice="Digita il numero dell'opzione (1-4): "

if "%choice%"=="1" (
    call ai-engine\scripts\bat\run_training.bat
    goto end
)
if "%choice%"=="2" (
    call ai-engine\scripts\bat\run_testing.bat
    goto end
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
        goto end
    )

    echo.
    echo Creazione della struttura del progetto...
    python ai-engine\scripts\create_project.py !commessa! !modello! !model_type!
    echo.

    echo Aggiunta della nuova commessa a DVC...
    call conda activate dvc
    if errorlevel 1 (
        echo ERRORE: Impossibile attivare l'ambiente Conda 'dvc'.
        goto end
    )
    pushd ai-data
    python ..\ai-engine\scripts\dvc_add_safe.py data/!commessa!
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
    pushd ai-engine
    python scripts\dvc_manager.py
    popd
    goto end
)

echo Scelta non valida. Riprova.
pause
goto menu

:end
echo.
call conda deactivate >nul 2>&1
echo Script terminato.
pause