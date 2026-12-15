@echo off
REM Download JPL's AVIRIS-NG methane benchmark scene ang20170616t212046: methane from covered dairy waste
REM lagoons near Corcoran, CA. Reflectance to data\raw\aviris\2017\, JPL's methane map to data\raw\benchmark\.
REM A few GB; resumes if stopped. Progress also in logs\20_benchmark_download.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\20_benchmark_download.py || exit /b 1
echo BENCHMARK DOWNLOAD DONE
