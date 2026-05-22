@echo off
setlocal enabledelayedexpansion

REM --- Definizione dello script di configurazione centrale ---
set "config_script=%~dp0..\config_paths.py"

REM --- Richiesta Input Utente ---
REM --- Mostra commesse disponibili in data/data ---
for /f "delims=" %%i in ('python "%config_script%" data') do set "data_root=%%i"
echo.
echo ===============================================
echo  Commesse disponibili. Scegli quale usare:
echo ===============================================
set "commessa="
set "commessa_listed=0"
set "idx=0"
if exist "%data_root%" (
    for /d %%d in ("%data_root%\*") do (
        set /a idx+=1
        for %%n in ("%%~nxd") do echo   [!idx!] %%~n
        if "!idx!" NEQ "" set "commessa_listed=1"
    )
) else (
    echo   [ATTENZIONE] Percorso non trovato.
)
echo ===============================================
echo.
echo Digita il numero della commessa (es. 1230 oppure indice):
set /p commessa_input=

:: Normalizza input (trim spazi)
set "commessa_input=%commessa_input: =%"

:: Prova sempre a mappare l'input come indice della lista
set "commessa_resolved="
set "idx=0"
for /d %%d in ("%data_root%\*") do (
    set /a idx+=1
    if "!idx!"=="%commessa_input%" set "commessa_resolved=%%~nxd"
)

:: Se mappato, usa la commessa risolta, altrimenti l'input come nome
if defined commessa_resolved (
    set "commessa=%commessa_resolved%"
) else (
    set "commessa=%commessa_input%"
)
if not defined commessa (
    echo Errore: Nessuna commessa inserita. Script terminato.
    pause
    exit /b
)
echo.

REM --- Chiamata allo script Python per la selezione interattiva del modello ---
for /f "delims=" %%i in ('python "!config_script!" parse_yaml') do set "parser_script=%%i"
if not exist "!parser_script!" (
    echo ERRORE: Script parser non trovato: !parser_script!
    pause
    exit /b
)

REM --- Esecuzione dello script Python per impostare le variabili d'ambiente ---
set "temp_vars_file=%TEMP%\artifact_run_vars.bat"
python "!parser_script!" %commessa% | findstr /B /I "set " > "!temp_vars_file!"
call "!temp_vars_file!"
del "!temp_vars_file!"

if not defined modello (
	echo.
	echo Utente ha annullato la selezione o si e' verificato un errore.
	echo Script terminato.
	echo.
    pause
    exit /b
)

REM --- Esecuzione del Training ---
set "train_script_key=%model_type%_train"
for /f "delims=" %%i in ('python "!config_script!" !train_script_key!') do set "train_script_path=%%i"

REM Normalizza il percorso agli slash di Windows per i controlli di esistenza
set "train_script_path_win=!train_script_path:/=\!"

if not exist "!train_script_path_win!" (
    echo ATTENZIONE: Script di training non trovato per il tipo !model_type! (!train_script_path_win!)
)

echo.
echo --- RIEPILOGO ---
echo.

echo  Commessa:         %commessa%
echo  Modello:          !modello!
echo  Tipo:             !model_type!
echo  Script Training:  !train_script_path_win!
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

echo Esecuzione dello script di training...

echo.

REM Assicura che Python possa importare i moduli in scripts/ (es. config_paths.py)
for %%p in ("%~dp0..") do set "SCRIPTS_DIR=%%~fp"
set "PYTHONPATH=%SCRIPTS_DIR%;%PYTHONPATH%"

python "!train_script_path_win!" %commessa% !modello!

if errorlevel 1 (
    echo.
    echo ATTENZIONE: Lo script di training sembra essere terminato con un errore.
    pause
)

echo.
echo --- Processo terminato ---
pause
