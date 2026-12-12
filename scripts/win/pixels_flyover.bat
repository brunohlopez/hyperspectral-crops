@echo off
REM Step 2 data: every in-field pixel on the 4 showcase lines (GPU), disagreement analysis, flyover layers.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\11_line_pixels.py || exit /b 1
"%PY%" scripts\12_pixel_disagreement.py || exit /b 1
"%PY%" scripts\13_flyover_export.py || exit /b 1
echo PIXELS AND FLYOVER DONE
