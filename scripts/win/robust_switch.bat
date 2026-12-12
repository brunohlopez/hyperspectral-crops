@echo off
REM Make the robust CNN the main model (cnn_tag: robust in config.yaml): its unseen-area CV, then the maps,
REM every in-field pixel, the disagreement analysis, the flyover layers and the result charts (both CNNs).
REM Long (about 2 hours). Each step's full output goes to logs\robust_step<N>.log; this window shows progress.
REM After a restart, Windows Smart App Control can block Python files the first time they load. So this first
REM checks that Python and every library start (retrying for up to 8 minutes), and runs a blocked step again.
setlocal
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
set SAC=-1058471934
set retries=0
if not exist logs mkdir logs

echo [%TIME%] checking that Python and its libraries can start ...
:check
"%PY%" scripts\win\python_check.py > logs\robust_check.log 2>&1
set rc=%ERRORLEVEL%
if "%rc%"=="0" goto checked
if not "%rc%"=="%SAC%" if not "%rc%"=="3" goto checkfail
set /a retries+=1
if %retries% gtr 8 goto checkfail
echo     Windows blocked a Python file (try %retries% of 8). Waiting 60 s for its online check ...
ping -n 61 127.0.0.1 > nul
goto check
:checkfail
echo     Python could not start (exit code %rc%). Last lines of logs\robust_check.log:
powershell -NoProfile -Command "Get-Content logs\robust_check.log -Tail 15"
if "%rc%"=="%SAC%" echo     Windows Smart App Control is still blocking Python, so nothing else was run.
exit /b 1
:checked
powershell -NoProfile -Command "Get-Content logs\robust_check.log -Tail 2"
set retries=0

echo [%TIME%] step 1/6: robust CNN, unseen-area CV (GPU) ...
:step1
"%PY%" scripts\08_train_cnn.py --cv spatial --drop-bands "750-770,1260-1280,1440-1520,1560-1630,1650-1670,1760-1800,1950-2020,2045-2075" --augment --tag robust > logs\robust_step1.log 2>&1
set rc=%ERRORLEVEL%
call :blocked %rc% logs\robust_step1.log && goto step1
if not "%rc%"=="0" (
  echo     FAILED with exit code %rc%. Last lines of logs\robust_step1.log:
  powershell -NoProfile -Command "Get-Content logs\robust_step1.log -Tail 15"
  exit /b 1
)
powershell -NoProfile -Command "Get-Content logs\robust_step1.log -Tail 3"

echo [%TIME%] step 2/6: prediction maps ...
:step2
"%PY%" scripts\10_prediction_maps.py --cv field > logs\robust_step2.log 2>&1
set rc=%ERRORLEVEL%
call :blocked %rc% logs\robust_step2.log && goto step2
if not "%rc%"=="0" (
  echo     FAILED with exit code %rc%. Last lines of logs\robust_step2.log:
  powershell -NoProfile -Command "Get-Content logs\robust_step2.log -Tail 15"
  echo     continuing with the next step
)
powershell -NoProfile -Command "Get-Content logs\robust_step2.log -Tail 3"

echo [%TIME%] step 3/6: every in-field pixel on all good lines (GPU, about an hour) ...
:step3
"%PY%" scripts\11_line_pixels.py > logs\robust_step3.log 2>&1
set rc=%ERRORLEVEL%
call :blocked %rc% logs\robust_step3.log && goto step3
if not "%rc%"=="0" (
  echo     FAILED with exit code %rc%. Last lines of logs\robust_step3.log:
  powershell -NoProfile -Command "Get-Content logs\robust_step3.log -Tail 15"
  exit /b 1
)
powershell -NoProfile -Command "Get-Content logs\robust_step3.log -Tail 3"

echo [%TIME%] step 4/6: pixel disagreement analysis and case studies ...
:step4
"%PY%" scripts\12_pixel_disagreement.py > logs\robust_step4.log 2>&1
set rc=%ERRORLEVEL%
call :blocked %rc% logs\robust_step4.log && goto step4
if not "%rc%"=="0" (
  echo     FAILED with exit code %rc%. Last lines of logs\robust_step4.log:
  powershell -NoProfile -Command "Get-Content logs\robust_step4.log -Tail 15"
  echo     continuing with the next step
)
powershell -NoProfile -Command "Get-Content logs\robust_step4.log -Tail 3"

echo [%TIME%] step 5/6: flyover crop layers, every line ...
:step5
"%PY%" scripts\13_flyover_export.py --lines all > logs\robust_step5.log 2>&1
set rc=%ERRORLEVEL%
call :blocked %rc% logs\robust_step5.log && goto step5
if not "%rc%"=="0" (
  echo     FAILED with exit code %rc%. Last lines of logs\robust_step5.log:
  powershell -NoProfile -Command "Get-Content logs\robust_step5.log -Tail 15"
  echo     continuing with the next step
)
powershell -NoProfile -Command "Get-Content logs\robust_step5.log -Tail 3"

echo [%TIME%] step 6/6: result charts (both CNNs) ...
:step6
"%PY%" scripts\09_results.py > logs\robust_step6.log 2>&1
set rc=%ERRORLEVEL%
call :blocked %rc% logs\robust_step6.log && goto step6
if not "%rc%"=="0" (
  echo     FAILED with exit code %rc%. Last lines of logs\robust_step6.log:
  powershell -NoProfile -Command "Get-Content logs\robust_step6.log -Tail 15"
  echo     continuing with the next step
)
powershell -NoProfile -Command "Get-Content logs\robust_step6.log -Tail 3"

echo [%TIME%] ROBUST MODEL IS NOW THE MAIN ONE
goto :eof

:blocked
REM %1 = a step's exit code, %2 = its log. Exits 0 (run the step again) when Windows blocked a Python file.
set "isblocked="
if "%~1"=="%SAC%" set isblocked=1
if not "%~1"=="0" findstr /C:"Application Control policy" "%~2" > nul 2>&1 && set isblocked=1
if not defined isblocked exit /b 1
set /a retries+=1
if %retries% gtr 5 exit /b 1
echo     Windows blocked a Python file (retry %retries% of 5). Waiting 60 s ...
ping -n 61 127.0.0.1 > nul
exit /b 0
