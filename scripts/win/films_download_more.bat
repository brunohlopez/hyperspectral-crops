@echo off
REM Download the lines for two more films (resumes if stopped; can run beside task 36):
REM   the two farm lines flown again in Sept 2022, for 2018 vs 2022 (about 10 GB), first;
REM   then the Santa Barbara front range on 29 Jun 2019 and 31 Jul 2020, before and after the Cave Fire
REM   of Nov 2019, both over part of the Thomas Fire scar (about 45 GB).
REM Progress also in logs\01b_download_parallel.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\01b_download_parallel.py --year 2022 --lines ang20220917t182556 ang20220917t180734 || exit /b 1
"%PY%" scripts\01b_download_parallel.py --year 2019 --lines ang20190629t201851 || exit /b 1
"%PY%" scripts\01b_download_parallel.py --year 2020 --lines ang20200731t201606 || exit /b 1
echo FILM DOWNLOADS (2018 VS 2022, CAVE FIRE) DONE
