@echo off
REM Re-run the disagreement analysis and the flyover export from saved pixel tables (no GPU, a few minutes).
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\12_pixel_disagreement.py || exit /b 1
"%PY%" scripts\13_flyover_export.py || exit /b 1
echo ANALYSIS AND EXPORT DONE
