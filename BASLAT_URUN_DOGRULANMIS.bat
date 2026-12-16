@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
if not exist ".transformers_candidate\transformers" goto missing
if not exist "BASLAT_URUN.bat" goto missing
set "PYTHONPATH=%CD%\.transformers_candidate"
set "PYTHONNOUSERSITE=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"
set "DDI_ADMIN_TOKEN="
echo Checking localhost port before loading packages or building frontend...
".venv\Scripts\python.exe" -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_STREAM); s.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1) if hasattr(socket,'SO_EXCLUSIVEADDRUSE') else None; s.bind(('127.0.0.1',8765)); s.close(); print('Port 8765: available')"
if errorlevel 1 goto busy
".venv\Scripts\python.exe" -c "from importlib import metadata as m; from pathlib import Path; import sys; p=Path('.transformers_candidate').resolve(); expected={'transformers': '5.27.0', 'huggingface-hub': '2.7.0', 'hf-xet': '1.8.2', 'httpx2': '2.18.1', 'httpcore2': '2.18.1', 'kernels': '0.19.1', 'tokenizers': '0.23.3', 'tomlkit': '0.15.3', 'truststore': '0.10.5', 'typer': '0.29.3', 'shellingham': '1.5.4'}; norm=lambda s:s.lower().replace('_','-'); found={norm(d.metadata['Name']):d.version for d in m.distributions(path=[str(p)])}; bad={k:(found.get(k),v) for k,v in expected.items() if found.get(k)!=v}; print('Candidate dependency mismatch:',bad) if bad else print('Candidate dependency versions: OK'); sys.exit(1 if bad else 0)"
if errorlevel 1 goto invalid
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto invalid
".venv\Scripts\python.exe" -c "import transformers as t, huggingface_hub as h, tokenizers as k, sentence_transformers as s, torch, numpy, sys; from pathlib import Path; p=Path('.transformers_candidate').resolve(); versions=(t.__version__,h.__version__,k.__version__,s.__version__,torch.__version__.split('+')[0],numpy.__version__); expected=('5.27.0','2.7.0','0.23.3','5.7.0','2.15.0','2.5.5'); print('Runtime:',versions); ok=versions==expected and all(Path(a.__file__).resolve().is_relative_to(p) for a in (t,h,k)); sys.exit(0 if ok else 1)"
if errorlevel 1 goto invalid
echo Verified candidate runtime. Starting Product Edition.
call "%~dp0BASLAT_URUN.bat"
exit /b %errorlevel%
:busy
echo Port 8765 cannot be bound. Stop the previous server with Ctrl+C.
netstat -ano -p tcp | findstr ":8765"
echo No processes were stopped automatically.
pause
exit /b 1
:invalid
echo Candidate runtime verification failed. No packages were changed.
pause
exit /b 1
:missing
echo Required existing project files or candidate packages are missing.
echo Place this batch file in the original DDI20 project folder.
pause
exit /b 1
