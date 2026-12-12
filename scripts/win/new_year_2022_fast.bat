@echo off
REM Download the 2022 test lines (resumes if stopped), cut out their fields, then score: the standard model,
REM the standard model with the mismatched bands blanked, and the robust model (if trained).
REM Progress also in logs\01b_download_parallel.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\01b_download_parallel.py --year 2022 --lines-file data\interim\selected_lines_2022.txt || exit /b 1
"%PY%" scripts\02_extract_pixels.py --year 2022 || exit /b 1
"%PY%" scripts\15_new_year_test.py || exit /b 1
"%PY%" scripts\15_new_year_test.py --mask-bands 1465-1470,1505-1510,1540-1545,1570-1585,1605-1625,1655-1665,1775-1780,1965-1975 --tag masked || exit /b 1
if exist models\cnn_field_robust\cnn_final.pt "%PY%" scripts\15_new_year_test.py --model models\cnn_field_robust\cnn_final.pt --tag robust
echo 2022 TEST DONE
