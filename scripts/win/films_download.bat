@echo off
REM Download the 2022 lines for the over-time films (resumes if stopped): 14 dates over Santa Barbara County
REM (NASA SHIFT, Feb-Sep 2022) and two farm lines flown again in Sept 2022. About 113 GB.
REM Progress also in logs\01b_download_parallel.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\01b_download_parallel.py --year 2022 --lines-file data\interim\selected_lines_films.txt || exit /b 1
echo FILM DOWNLOADS DONE
