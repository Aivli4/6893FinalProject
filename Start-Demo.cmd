@echo off
setlocal
cd /d "%~dp0"
set "OPENBLAS_NUM_THREADS=1"
if not exist "runtime\python.exe" goto missing
"runtime\python.exe" -m healthmon demo-loop %*
if errorlevel 1 goto failed
if "%~1"=="" start "" "%CD%\demo\index.html"
exit /b 0

:missing
echo The bundled Windows x64 runtime is missing. Extract the complete ZIP first.
goto failed
:failed
echo The demo did not start. See the message above.
if "%HEALTHMON_NONINTERACTIVE%"=="" pause
exit /b 1
