@echo off
REM Band test: score the 2018 CNN on 2022 with the bands where the 2022 processing differs blanked
REM (residuals next to water and CO2 absorptions). Results in figures\new_year\masked\
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\15_new_year_test.py --mask-bands 1465-1470,1505-1510,1540-1545,1570-1585,1605-1625,1655-1665,1775-1780,1965-1975 --tag masked || exit /b 1
echo BAND TEST DONE
