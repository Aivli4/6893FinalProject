@echo off
setlocal
cd /d "%~dp0"
set "OPENBLAS_NUM_THREADS=1"
if not exist "runtime\python.exe" goto missing
"runtime\python.exe" -m healthmon train-loop %*
if errorlevel 1 goto failed
if not "%~1"=="" exit /b 0
call "%~dp0Start-Demo.cmd"
exit /b %errorlevel%

:missing
echo The bundled Windows x64 runtime is missing. Extract the complete ZIP first.
goto failed
:failed
echo Training failed. See the message above.
if "%HEALTHMON_NONINTERACTIVE%"=="" pause
exit /b 1
