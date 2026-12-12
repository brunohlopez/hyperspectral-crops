@echo off
REM Runs extraction -> dataset -> plots -> scene preview, stopping at the first error.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\02_extract_pixels.py || exit /b 1
"%PY%" scripts\03_build_dataset.py || exit /b 1
"%PY%" scripts\04_plot_spectra.py || exit /b 1
"%PY%" scripts\05_scene_preview.py || exit /b 1
echo PIPELINE DONE
