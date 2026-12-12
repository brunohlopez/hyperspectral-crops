@echo off
REM New-year test data: download the Sept 2022 lines in data\interim\selected_lines_2022.txt (~180 GB)
REM and cut out their labeled fields. 2022 is a holdout year (config.yaml): it never enters training.
REM If Earthdata asks for your username and password, type them in this terminal.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\01_download.py --year 2022 --lines-file data\interim\selected_lines_2022.txt || exit /b 1
"%PY%" scripts\02_extract_pixels.py --year 2022 || exit /b 1
echo 2022 DOWNLOAD AND EXTRACTION DONE
