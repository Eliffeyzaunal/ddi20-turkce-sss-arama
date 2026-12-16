@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto fail
if not exist "frontend\node_modules" goto fail
pushd frontend
call npm.cmd run build
if errorlevel 1 goto buildfail
popd
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set TOKENIZERS_PARALLELISM=false
".venv\Scripts\python.exe" product_server.py --port 8765
if errorlevel 1 goto fail
exit /b 0
:buildfail
popd
:fail
echo Product Edition baslatilamadi. Mevcut V15 kurulumu ve frontend node_modules gerekli.
pause
exit /b 1
