@echo off
REM Step 1 results package:
REM   1. re-train the 1D-CNN (field + spatial CV) so it also saves fold models and field predictions
REM   2. prediction maps on the flight lines (GPU)
REM   3. fair random forest: shape features at 300 px/field, the same pixels the CNN sees (CPU, slow)
REM   4. comparison chart, per-crop scores, confusion matrices
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\08_train_cnn.py --cv field || exit /b 1
"%PY%" scripts\08_train_cnn.py --cv spatial || exit /b 1
"%PY%" scripts\10_prediction_maps.py --cv field || exit /b 1
"%PY%" scripts\09_results.py || exit /b 1
"%PY%" scripts\07_experiments.py --only E4 --px-per-field 300 --tag px300 || exit /b 1
"%PY%" scripts\09_results.py || exit /b 1
echo RESULTS PACKAGE DONE
