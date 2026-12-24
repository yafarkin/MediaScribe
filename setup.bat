@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set "UV_PYTHON_INSTALL_DIR=%CD%\.cache\python"
set "UV_CACHE_DIR=%CD%\.cache\uv-cache"
set "PROBE=import sys, venv, ensurepip; sys.exit(sys.version_info[:2] not in [(3,11),(3,12)])"
for %%P in (".venv\Scripts\python.exe" ".cache\gigaam-env\Scripts\python.exe") do (
    if exist "%%~P" (
        "%%~P" -c "%PROBE%" >nul 2>&1 && set "PY=%%~P" && goto run
    )
)
for /d %%D in (".cache\python\cpython-3.12*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "%PROBE%" >nul 2>&1 && set "PY=%%~D\python.exe" && goto run
    )
)
py -3.12 -c "%PROBE%" >nul 2>&1 && goto py312
py -3.11 -c "%PROBE%" >nul 2>&1 && goto py311
for /f "delims=" %%P in ('where python.exe 2^>nul ^| findstr /i /v "WindowsApps"') do (
    "%%P" -c "%PROBE%" >nul 2>&1 && set "PY=%%P" && goto run
)
echo Python 3.11 or 3.12 with venv and ensurepip required.
for %%A in (%*) do if /i "%%~A"=="--check" exit /b 1
choice /m "Download uv and Python 3.12 into the project .cache folder"
if errorlevel 2 exit /b 1
set "UV_ARCH=x86_64"
set "UV_HASH=eb02fd95d8e0eed462b4a67ecdd320d865b38c560bffcda9a0b87ec944bdf036"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
    set "UV_ARCH=aarch64"
    set "UV_HASH=79e1398ec98681b1b0494ed3485b0f4565e98a7db109a3f205d0fcdc6a1992f7"
)
set "UV_DIR=.cache\uv-%RANDOM%-%RANDOM%"
mkdir "%UV_DIR%" || exit /b 1
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; $zip=Join-Path $env:UV_DIR 'uv.zip'; Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.9.26/uv-%UV_ARCH%-pc-windows-msvc.zip' -OutFile $zip; if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $env:UV_HASH) {throw 'uv checksum mismatch'}; Expand-Archive -LiteralPath $zip -DestinationPath $env:UV_DIR" || exit /b 1
"%UV_DIR%\uv.exe" python install 3.12 --no-bin --no-registry || exit /b 1
"%UV_DIR%\uv.exe" python find --managed-python 3.12 > "%UV_DIR%\python.txt" || exit /b 1
set /p "PY="<"%UV_DIR%\python.txt"
:run
"%PY%" bootstrap.py %*
exit /b %errorlevel%
:py312
py -3.12 bootstrap.py %*
exit /b %errorlevel%
:py311
py -3.11 bootstrap.py %*
exit /b %errorlevel%
