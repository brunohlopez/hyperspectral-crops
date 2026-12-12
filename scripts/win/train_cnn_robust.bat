@echo off
REM Retrain the CNN on 2018 without the bands next to water, CO2, CH4 and O2 absorptions (where processing
REM versions disagree) and with augmentation, then score it on the 2022 lines extracted so far.
REM Writes models\cnn_field_robust\ (the standard models stay as they are) and figures\new_year\robust\
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\08_train_cnn.py --cv field --drop-bands 750-770,1260-1280,1440-1520,1560-1630,1650-1670,1760-1800,1950-2020,2045-2075 --augment --tag robust || exit /b 1
"%PY%" scripts\15_new_year_test.py --model models\cnn_field_robust\cnn_final.pt --tag robust || exit /b 1
echo ROBUST MODEL DONE
