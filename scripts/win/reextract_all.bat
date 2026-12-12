@echo off
REM Re-extracts every line with the current config (e.g. after changing max_pixels_per_field),
REM then builds the dataset, plots, and scene previews.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\02_extract_pixels.py --overwrite || exit /b 1
"%PY%" scripts\03_build_dataset.py || exit /b 1
"%PY%" scripts\04_plot_spectra.py || exit /b 1
"%PY%" scripts\04_plot_spectra.py --all-crops || exit /b 1
"%PY%" scripts\05_scene_preview.py || exit /b 1
echo PIPELINE DONE
