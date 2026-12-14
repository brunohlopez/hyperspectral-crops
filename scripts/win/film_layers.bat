@echo off
REM Layers for the date films (scripts\17_film_layers.py): the two 2018 farm lines with their Sept 2022
REM flights (the model runs on the GPU), the Cave Fire before and after, and the Santa Barbara time-lapse.
REM About 15 minutes. Progress also in logs\17_film_layers.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\17_film_layers.py pair --base ang20181005t223055 --other ang20220917t182556 || exit /b 1
"%PY%" scripts\17_film_layers.py pair --base ang20181009t180554 --other ang20220917t180734 || exit /b 1
"%PY%" scripts\17_film_layers.py burn || exit /b 1
"%PY%" scripts\17_film_layers.py timelapse || exit /b 1
echo FILM LAYERS DONE
