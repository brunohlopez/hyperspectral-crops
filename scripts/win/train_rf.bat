@echo off
REM Random forest on 2018: 352-band grid, then the same without the leftover water-vapor dips (comparison).
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\06_train_rf.py || exit /b 1
"%PY%" scripts\06_train_rf.py --drop-residual-wv || exit /b 1
echo TRAINING DONE
