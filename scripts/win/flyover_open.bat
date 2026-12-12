@echo off
REM Open the AVIRIS flyover in your browser through a small local web server (http://127.0.0.1:8765).
REM Browsers will not load the flyover data straight from disk. Terminate the task (or close the window) to stop it.
setlocal
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\serve_flyover.py %*
