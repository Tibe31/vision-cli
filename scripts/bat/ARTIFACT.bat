@echo off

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
    python ai-engine\scripts\create_project.py
    echo.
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
echo Script terminato.
pause
