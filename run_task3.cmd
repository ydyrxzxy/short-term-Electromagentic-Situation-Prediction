@echo off
setlocal
set "INPUT=%~f1"
pushd "%~dp0"
set "PY=%USERPROFILE%\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe"
if not exist "%PY%" set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not defined INPUT set "INPUT=%CD%\input"
if "%~1"=="" if not exist "%INPUT%\field.json" if exist "data\demo_input\field.json" (
    echo DEMO ONLY - do not submit sample results.
    set "INPUT=%CD%\data\demo_input"
)
set "OUT=outputs\run_%RANDOM%_%RANDOM%"

if not exist "%INPUT%\field.json" (
    echo Drag the folder containing field.json, occupancy.json and track.json onto run_task3.cmd
    popd
    if "%~1"=="" pause
    exit /b 2
)
"%PY%" -X utf8 -I -B engine\launch.py --config configs\official_pipeline.json --history "%INPUT%" --output "%OUT%"
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" echo Output in "%CD%\%OUT%"
popd
if "%~1"=="" pause
exit /b %RC%
