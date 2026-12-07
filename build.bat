@echo off
setlocal
set "VCVARS="
if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS (
    echo Could not find Visual Studio x64 C++ build tools.
    exit /b 1
)
call "%VCVARS%" >nul
if not exist build mkdir build
cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /GL /arch:AVX2 /fp:fast /EHsc /MD /DNDEBUG ^
   /Fo:build\ /Fe:build\qwen4_engine.exe ^
   src\gguf_loader.cpp src\ple_cache.cpp src\tokenizer.cpp src\quant_avx512.cpp ^
   src\cuda_backend.cpp src\engine.cpp src\http_server.cpp src\main.cpp ^
   /link /LTCG Synchronization.lib ws2_32.lib Shell32.lib
if errorlevel 1 exit /b 1
echo Build succeeded: build\qwen4_engine.exe
