@echo off
REM Flyover pictures for every flight line: 14 (band composites and indices from each cube),
REM then 13 for the crop layers of every line. Long: reads all 18 cubes (~100 GB).
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\14_flyover_views.py || exit /b 1
"%PY%" scripts\13_flyover_export.py --lines all || exit /b 1
echo FLYOVER VIEWS DONE
