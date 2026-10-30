@echo off
REM ============================================================
REM  Run from source (for cmd.exe users)
REM
REM  Usage:
REM      run.cmd                          Launch the GUI
REM      run.cmd -Cli in.mp4 -o out.mp4 --rect 20,20,240,90
REM      run.cmd -Cli in.mp4 --detect-only
REM      run.cmd D:\videos\my.mp4         Open that file in the GUI
REM
REM  NOTE: keep this file ASCII-only and do NOT add "chcp" here.
REM  Changing the code page inside a .cmd file makes cmd.exe re-read
REM  the file bytes with the new code page, which corrupts parsing of
REM  every following line. Python 3.6+ writes Unicode straight to the
REM  Windows console, so Chinese output is correct without chcp.
REM ============================================================
setlocal
cd /d "%~dp0"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    where py >nul 2>nul && set "PY=py"
)
if not defined PY (
    echo ERROR: Python not found. Install Python 3.10+ and add it to PATH.
    exit /b 1
)

if exist ".pylibs" set "PYTHONPATH=%~dp0.pylibs"

where ffmpeg >nul 2>nul
if errorlevel 1 (
    if not defined VWC_FFMPEG_DIR echo WARNING: ffmpeg not found in PATH. Install FFmpeg or set VWC_FFMPEG_DIR.
)

%PY% -m app.main %*
exit /b %ERRORLEVEL%
