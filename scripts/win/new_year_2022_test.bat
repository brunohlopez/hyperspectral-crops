@echo off
REM Score the 2018 CNN on the 2022 lines downloaded so far (cuts out fields of any new line first).
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\02_extract_pixels.py --year 2022 || exit /b 1
"%PY%" scripts\15_new_year_test.py || exit /b 1
echo 2022 TEST DONE
