@echo off
REM Windows Smart App Control blocks DLLs in some brand-new package releases.
REM Pin older, widely used versions, report what loads, then run the pipeline.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" -m pip install --no-cache-dir "pyarrow==17.0.0" "scikit-learn==1.5.2"
"%PY%" scripts\check_env.py
call scripts\win\run_pipeline.bat || exit /b 1
