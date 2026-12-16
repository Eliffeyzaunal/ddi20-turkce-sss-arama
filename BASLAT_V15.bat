@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto fail
if not exist "frontend\node_modules" goto fail
set "PORT=8765"
if not "%~1"=="" set "PORT=%~1"
pushd frontend
call npm.cmd run build
if errorlevel 1 goto buildfail
popd
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
echo Open http://127.0.0.1:%PORT%
".venv\Scripts\python.exe" app.py --port %PORT%
if errorlevel 1 goto fail
exit /b 0
:buildfail
popd
:fail
echo Baslatma basarisiz. Terminal hatasini inceleyin. V15 bagimliliklari ve node_modules gerekli.
pause
exit /b 1
