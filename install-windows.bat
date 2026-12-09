@echo off
REM ============================================================
REM  MeloWave Samples - Windows installer
REM  Copies the VST3 plugin and its sample bank into the
REM  standard VST3 folder. Run this file from the unzipped
REM  release folder (next to "MeloWave Samples.vst3").
REM ============================================================

setlocal

REM --- Request administrator rights (needed for Program Files) ---
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting administrator rights...
    powershell -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set "SRC=%~dp0"
set "DEST=%CommonProgramFiles%\VST3"

if not exist "%SRC%MeloWave Samples.vst3" (
    echo ERROR: "MeloWave Samples.vst3" was not found next to this installer.
    echo Please unzip the release archive first, then run this file
    echo from inside the unzipped folder.
    pause
    exit /b 1
)

echo Installing MeloWave Samples to "%DEST%" ...
if not exist "%DEST%" mkdir "%DEST%"

xcopy "%SRC%MeloWave Samples.vst3" "%DEST%\MeloWave Samples.vst3\" /E /I /Y /Q
if %errorlevel% neq 0 (
    echo ERROR: could not copy the plugin.
    pause
    exit /b 1
)

if exist "%SRC%Samples" (
    xcopy "%SRC%Samples" "%DEST%\Samples\" /E /I /Y /Q
    echo Sample bank copied next to the plugin.
)

echo.
echo Done! MeloWave Samples is installed.
echo Open your DAW and rescan your plugins:
echo   FL Studio : Options ^> Manage plugins ^> Find more plugins
echo   Ableton   : Preferences ^> Plug-ins ^> Rescan
echo   Cubase    : Studio ^> VST Plug-in Manager ^> Rescan
echo The plugin appears as "MeloWave Samples" (MeloWave Studio).
echo.
pause
