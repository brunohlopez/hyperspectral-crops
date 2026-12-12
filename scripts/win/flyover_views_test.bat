@echo off
REM Quick test of the flyover views: the first 1500 rows of one line (about a minute).
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\14_flyover_views.py --lines ang20180922t200321 --max-rows 1500 || exit /b 1
echo FLYOVER VIEWS TEST DONE
