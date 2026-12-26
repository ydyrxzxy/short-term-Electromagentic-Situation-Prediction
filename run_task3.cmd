@echo off
setlocal
set "INPUT=%~f1"
set "PROFILE=%~2"
if not defined PROFILE set "PROFILE=default"
pushd "%~dp0"
set "PY=%USERPROFILE%\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe"
if not exist "%PY%" set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not defined INPUT set "INPUT=%CD%\input"
if "%~1"=="" if not exist "%INPUT%" if exist "data\demo_input\field.json" (
    echo DEMO ONLY - do not submit sample results.
    set "INPUT=%CD%\data\demo_input"
)
if not exist "%INPUT%\field.json" (
    echo Drag the folder containing field.json, occupancy.json and track.json onto run_task3.cmd
    popd
    if "%~1"=="" pause
    exit /b 2
)
"%PY%" -X utf8 -I -B engine\launch.py --profile "%PROFILE%" --history "%INPUT%" --runs-dir outputs
set "RC=%ERRORLEVEL%"
popd
if "%~1"=="" pause
exit /b %RC%
