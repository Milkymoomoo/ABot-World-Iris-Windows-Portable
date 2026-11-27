@echo off
rem ===========================================================================
rem  ABot-World Iris - PLAY.bat
rem  Starts this folder's Iris container in Docker, waits until the web page is
rem  ready, then opens it in your browser (http://localhost:7860 by default).
rem  Options: PLAY.bat [480p|576p|720p|bf16|int8|nvfp4|path\to.yaml] [nobrowser] [dryrun]
rem ===========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title ABot-World Iris - Play
set "ARGS="
:args
if "%~1"=="" goto run
set "KNOWN="
if /i "%~1"=="nobrowser" set "ARGS=%ARGS% -NoBrowser" & set "KNOWN=1"
if /i "%~1"=="dryrun"    set "ARGS=%ARGS% -DryRun"    & set "KNOWN=1"
if not defined KNOWN set "ARGS=%ARGS% -Preset "%~1""
shift
goto args
:run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0portable\tools\play.ps1" %ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo Iris did not start. Look for the red FAIL line and its "How to fix" hint above.
  pause
  exit /b %RC%
)
echo This window closes by itself in 15 seconds.
timeout /t 15 >nul 2>&1
exit /b 0
