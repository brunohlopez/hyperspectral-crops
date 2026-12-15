@echo off
REM Methane check: a cluster-tuned matched filter for methane on every downloaded line (no new imagery).
REM Writes figures\methane\ (each line, and crops of each line's top candidates),
REM data\interim\methane\ and data\interim\methane_candidates.csv. About 30-60 minutes, no GPU.
REM Progress in logs\18_methane.log
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
"%PY%" scripts\18_methane.py || exit /b 1
echo METHANE CHECK DONE
