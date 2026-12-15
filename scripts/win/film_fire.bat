@echo off
REM Film 5 layers: the Mosquito Fire on 9 Sep 2022 as it burned (smoke in true color, shortwave IR through it,
REM the fire's own glow, the CAL FIRE perimeters and a stop at each fire front). A few minutes, no GPU.
REM Progress in logs\17_film_layers.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\17_film_layers.py fire || exit /b 1
echo FIRE FILM LAYERS DONE
