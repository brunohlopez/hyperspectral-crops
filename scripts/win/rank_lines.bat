@echo off
REM Ranks flight lines by labeled crop fields. Writes data\interim\aviris_lines_*_ranked.csv. Downloads only crop maps.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\01_download.py --year 2018 --rank --i15 || exit /b 1
"%PY%" scripts\01_download.py --year 2017 --months 6 7 --rank --i15 || exit /b 1
echo RANKING DONE
