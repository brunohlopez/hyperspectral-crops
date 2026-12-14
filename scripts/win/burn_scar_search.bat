@echo off
REM Find AVIRIS-NG lines over California burn scars: NASA CMR footprints for every year, crossed with CAL FIRE
REM perimeters. Downloads no imagery, takes a minute or two. Results in data\interim\burn_scar_best.csv and
REM logs\16_burn_scar_search.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\16_burn_scar_search.py %* || exit /b 1
echo BURN SCAR SEARCH DONE
