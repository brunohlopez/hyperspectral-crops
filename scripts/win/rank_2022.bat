@echo off
REM Rank the AVIRIS-NG lines flown Aug-Oct 2022 by labeled crop fields, for testing the 2018 model on a new year.
REM Downloads the 2022 crop map if it is missing; downloads no flight lines.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\01_download.py --year 2022 --months 8 9 10 --rank --i15 || exit /b 1
echo RANKING DONE
