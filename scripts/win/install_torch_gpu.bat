@echo off
REM Installs the CUDA build of PyTorch into the hsc env (RTX 50-series needs CUDA 12.8+), checks the GPU,
REM then runs a short CNN smoke test on the real data.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu130
"%PY%" scripts\check_gpu.py
if errorlevel 1 (
  echo --- CUDA 13.0 build did not work, trying the CUDA 12.8 build ---
  "%PY%" -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
  "%PY%" scripts\check_gpu.py || exit /b 1
)
echo --- CNN smoke test (small sample, 2 epochs) ---
"%PY%" scripts\08_train_cnn.py --px-per-field 20 --epochs 2 --steps 30 || exit /b 1
echo GPU SETUP DONE
