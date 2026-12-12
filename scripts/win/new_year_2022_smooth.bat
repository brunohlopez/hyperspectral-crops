@echo off
REM Noise test: score the 2018 CNN on the 2022 lines with the 2022 spectra smoothed over 2, 3 and 5 bands
REM (2022 pixels are ~2-3x noisier band to band than the 2018 training data). Results in figures\new_year\smooth<k>\
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
for %%k in (2 3 5) do "%PY%" scripts\15_new_year_test.py --smooth %%k --tag smooth%%k || exit /b 1
echo SMOOTHING TEST DONE
