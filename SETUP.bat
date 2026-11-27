@echo off
rem ===========================================================================
rem  ABot-World Iris - SETUP.bat   (run once)
rem  Step-by-step setup for the Docker version of Iris: checks your NVIDIA card,
rem  Docker Desktop, the optional memory setting, downloads the Iris image and
rem  the model files into this folder, then offers to start PLAY.bat.
rem  Options: SETUP.bat [yes] [nomodels] [nowsl] [nolaunch] [dryrun] [480p|576p|720p|bf16|int8|nvfp4]
rem ===========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title ABot-World Iris - Setup
if not exist "%~dp0portable\tools\setup_wizard.ps1" (
  echo The portable folder is missing. Download the full project again and unzip all of it.
  pause
  exit /b 1
)
set "ARGS="
:args
if "%~1"=="" goto run
set "KNOWN="
if /i "%~1"=="yes"      set "ARGS=%ARGS% -Yes"      & set "KNOWN=1"
if /i "%~1"=="nomodels" set "ARGS=%ARGS% -NoModels" & set "KNOWN=1"
if /i "%~1"=="nowsl"    set "ARGS=%ARGS% -NoWsl"    & set "KNOWN=1"
if /i "%~1"=="nolaunch" set "ARGS=%ARGS% -NoLaunch" & set "KNOWN=1"
if /i "%~1"=="dryrun"   set "ARGS=%ARGS% -DryRun"   & set "KNOWN=1"
if not defined KNOWN set "ARGS=%ARGS% -Preset "%~1""
shift
goto args
:run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0portable\tools\setup_wizard.ps1" %ARGS%
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo Setup finished.) else (echo Setup did not finish. Look for the red FAIL line and its "How to fix" hint above, then run SETUP.bat again - it picks up where it stopped.)
pause
exit /b %RC%
