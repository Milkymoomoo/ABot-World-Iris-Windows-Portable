@echo off
rem Builds portable\release\ABot-World-Iris-<date>.zip (code only, no models, no personal saves)
rem for a GitHub Release. Users unzip it, double-click SETUP.bat, then PLAY.bat.
setlocal EnableExtensions
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\build_release.ps1" %*
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
