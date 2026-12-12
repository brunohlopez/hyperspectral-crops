@echo off
REM Do the i15 field outlines line up with each flight line's image? (about 10 minutes, no GPU)
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\02b_check_alignment.py || exit /b 1
echo ALIGNMENT CHECK DONE
