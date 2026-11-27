@echo off
rem ===========================================================================
rem  ABot-World Iris - STOP.bat
rem  Stops and removes this folder's Iris container (docker compose down) and any
rem  other leftover Iris container, so the GPU, RAM and swap are always freed.
rem  Options: STOP.bat [remove] [dryrun]
rem ===========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title ABot-World Iris - Stop
set "ARGS="
:args
if "%~1"=="" goto run
if /i "%~1"=="remove" set "ARGS=%ARGS% -Remove"
if /i "%~1"=="dryrun" set "ARGS=%ARGS% -DryRun"
shift
goto args
:run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0portable\tools\stop.ps1" %ARGS%
set "RC=%ERRORLEVEL%"
timeout /t 5 >nul 2>&1
exit /b %RC%
