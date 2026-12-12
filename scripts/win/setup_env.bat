@echo off
REM Creates the "hsc" conda env (if missing) and installs the pipeline's packages.
set "CONDA=%USERPROFILE%\miniconda3\Scripts\conda.exe"
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
if not exist "%PY%" (
  echo Creating conda env hsc ...
  "%CONDA%" create -n hsc -c conda-forge --override-channels python=3.11 -y || exit /b 1
)
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt || exit /b 1
"%PY%" -c "import geopandas, rasterio, earthaccess; print('ENV OK - GDAL', rasterio.__gdal_version__)"
