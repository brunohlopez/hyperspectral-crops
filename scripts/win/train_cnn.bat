@echo off
REM 1D-CNN on the GPU: field-grouped CV (unseen fields), then spatial CV (unseen 10 km areas).
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\08_train_cnn.py --cv field || exit /b 1
"%PY%" scripts\08_train_cnn.py --cv spatial || exit /b 1
echo CNN TRAINING DONE
