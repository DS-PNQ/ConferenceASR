@echo off
rem ConfLive one-click: first run installs everything + downloads models, later runs just launch.
rem Needs: Windows, Python 3.11 (3.12 works but without DeepFilterNet denoise), internet on first run,
rem and either a built gpui-ui\target\release\conflive.exe or Rust (cargo) to build it.
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo [1/4] Creating Python venv...
  py -3.11 -m venv .venv 2>nul || (
    echo [!] Python 3.11 not found - using default Python. DeepFilterNet denoise needs 3.11:
    echo     https://www.python.org/downloads/release/python-3119/
    py -3 -m venv .venv 2>nul || python -m venv .venv || (echo [!] No Python found. & pause & exit /b 1)
  )
)

if not exist ".venv\.setup-done" (
  echo [2/4] Installing Python packages ^(several GB, one time^)...
  "%PY%" -m pip install --upgrade pip
  set "TORCH_IDX=https://download.pytorch.org/whl/cpu"
  where nvidia-smi >nul 2>nul && set "TORCH_IDX=https://download.pytorch.org/whl/cu126"
  call "%PY%" -m pip install torch torchaudio --index-url %%TORCH_IDX%% || goto :fail
  "%PY%" -m pip install -r requirements.txt || goto :fail
  "%PY%" -m pip install --no-deps rapidocr_onnxruntime || goto :fail
  "%PY%" -m pip install deepfilternet || echo [!] deepfilternet unavailable on this Python - denoise stays off.
  echo ok> ".venv\.setup-done"
)

rem Nemotron diarizer sidecar: transformers 5.19 in its own folder (backend keeps 4.57 for Hy-MT)
if not exist "..\diardeps\transformers" (
  "%PY%" -m pip install --no-deps --target ..\diardeps "transformers==5.19.0" "huggingface_hub>=1.31,<2" "tokenizers>=0.23.1,<0.24" || echo [!] diardeps install failed - diarizer falls back to NeMo Titanet.
)

if not exist "models\.downloaded" (
  echo [3/4] Downloading models ^(ASR, Hy-MT3, DeepFilterNet, Nemotron diarizer, Titanet^)...
  "%PY%" scripts\download_models.py || goto :fail
  echo ok> "models\.downloaded"
)

rem Listen-button voices: OnSpeak47 Piper pack rev6 (vi/en/zh, 199 MB, CPU only)
if not exist "models\tts\piper_zh" (
  "%PY%" scripts\get_tts.py || echo [!] TTS voices download failed - Listen buttons fall back to the system voice.
)

echo [4/4] Launching the app...
set "APP=gpui-ui\target\release\conflive.exe"
if not exist "%APP%" (
  where cargo >nul 2>nul || (echo [!] %APP% missing and Rust not found. Install Rust ^(https://rustup.rs^) or copy a built conflive.exe there. & pause & exit /b 1)
  rem precompiled DirectX shaders: no Windows SDK (fxc.exe) needed
  set "GPUI_SHADERS_DIR=%~dp0gpui-ui\shaders"
  pushd gpui-ui
  cargo build --release || (popd & goto :fail)
  popd
)
start "" "%APP%"
exit /b 0

:fail
echo [!] Setup failed - see the error above. Fix it and run ConfLive.bat again (finished steps are skipped).
pause
exit /b 1
