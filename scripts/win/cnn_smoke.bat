@echo off
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\08_train_cnn.py --px-per-field 20 --epochs 2 --steps 30 || exit /b 1
echo SMOKE TEST DONE
