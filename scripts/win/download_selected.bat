@echo off
REM Downloads the lines listed in data\interim\selected_lines_<year>.txt
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
if exist data\interim\selected_lines_2018.txt "%PY%" scripts\01_download.py --year 2018 --lines-file data\interim\selected_lines_2018.txt || exit /b 1
if exist data\interim\selected_lines_2017.txt "%PY%" scripts\01_download.py --year 2017 --months 6 7 --lines-file data\interim\selected_lines_2017.txt || exit /b 1
echo DOWNLOADS DONE
