@echo off
REM Retrain and redo every result without the flight lines listed under exclude_lines in config.yaml.
REM Long (about 3-4 hours): CNN first, then the per-pixel analysis and flyover data, then the random forests.
REM Each step's full output goes to logs\retrain_step<N>.log; this window shows progress.
REM The earlier results are copied once to models\archive_before_exclusions\ for a before/after comparison.
setlocal
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
if not exist logs mkdir logs
if not exist models\archive_before_exclusions (
  echo Archiving the earlier results to models\archive_before_exclusions ...
  xcopy models\experiments models\archive_before_exclusions\experiments\ /E /I /Y /Q
  xcopy models\cnn_field models\archive_before_exclusions\cnn_field\ /E /I /Y /Q
  xcopy models\cnn_spatial models\archive_before_exclusions\cnn_spatial\ /E /I /Y /Q
  xcopy figures\results models\archive_before_exclusions\figures_results\ /E /I /Y /Q
  if exist figures\predictions\pred_field_ang20181010t191456.png move /Y figures\predictions\pred_field_ang20181010t191456.png models\archive_before_exclusions\
  if exist figures\predictions\pred_field_ang20181010t191456.parquet move /Y figures\predictions\pred_field_ang20181010t191456.parquet models\archive_before_exclusions\
  if exist flyover\data\ang20181010t191456 move /Y flyover\data\ang20181010t191456 models\archive_before_exclusions\flyover_ang20181010t191456
)
call :step 1 "CNN, unseen-field CV (GPU)" scripts\08_train_cnn.py --cv field || exit /b 1
call :step 2 "CNN, unseen-area CV (GPU)" scripts\08_train_cnn.py --cv spatial || exit /b 1
call :step 3 "prediction maps" scripts\10_prediction_maps.py --cv field
call :step 4 "every in-field pixel on all good lines (GPU, about an hour)" scripts\11_line_pixels.py
call :step 5 "pixel disagreement analysis and case studies" scripts\12_pixel_disagreement.py
call :step 6 "flyover export" scripts\13_flyover_export.py
call :step 7 "result charts (CNN)" scripts\09_results.py
call :step 8 "random forest experiment grid (CPU, slow)" scripts\07_experiments.py || exit /b 1
call :step 9 "fair random forest, 300 px per field (CPU, slow)" scripts\07_experiments.py --only E4 --px-per-field 300 --tag px300 || exit /b 1
call :step 10 "result charts (all models)" scripts\09_results.py
echo [%TIME%] RETRAIN AND RESULTS DONE
exit /b 0

:step
set "N=%~1"
set "LABEL=%~2"
shift
shift
echo [%TIME%] step %N%/10: %LABEL% ...
"%PY%" %1 %2 %3 %4 %5 %6 %7 %8 > logs\retrain_step%N%.log 2>&1
if errorlevel 1 (
  echo     FAILED, last lines of logs\retrain_step%N%.log:
  powershell -NoProfile -Command "Get-Content logs\retrain_step%N%.log -Tail 15"
  exit /b 1
)
powershell -NoProfile -Command "Get-Content logs\retrain_step%N%.log -Tail 3"
exit /b 0
