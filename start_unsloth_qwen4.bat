@echo off
setlocal
set "ENGINE_EXE=%~dp0build\qwen4_engine.exe"
if not exist "%ENGINE_EXE%" set "ENGINE_EXE=%~dp0qwen4_engine.exe"
netstat -ano | findstr "127.0.0.1:8080 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    start "Qwen4 Engine Server (Port 8080)" /min "%ENGINE_EXE%" --serve 8080
    timeout /t 3 /nobreak >nul
)
set "UNSLOTH_EXE=%LOCALAPPDATA%\Unsloth Studio (Desktop)\unsloth-studio.exe"
tasklist /FI "IMAGENAME eq unsloth-studio.exe" 2>nul | find /I "unsloth-studio.exe" >nul
if errorlevel 1 (
    if exist "%UNSLOTH_EXE%" start "" "%UNSLOTH_EXE%"
)
endlocal
