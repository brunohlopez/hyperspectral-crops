@echo off
REM Re-draw the result charts and prediction maps from saved models (no training).
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\10_prediction_maps.py --cv field || exit /b 1
"%PY%" scripts\09_results.py || exit /b 1
echo CHARTS DONE
