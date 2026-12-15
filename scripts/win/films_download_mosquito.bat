@echo off
REM Download the two lines flown over the Mosquito Fire on 9 Sep 2022, three days after it started
REM and while it was still burning (about 20 GB; resumes if stopped). Both also cross the 2014 King Fire scar.
REM Progress also in logs\01b_download_parallel.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\01b_download_parallel.py --year 2022 --lines ang20220909t220258 ang20220909t215237 || exit /b 1
echo MOSQUITO FIRE DOWNLOADS DONE
