@echo off
REM Experiment grid E0-E6 (random forest): what each data/evaluation change does to accuracy.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\07_experiments.py || exit /b 1
echo EXPERIMENTS DONE
