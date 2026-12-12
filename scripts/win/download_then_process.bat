@echo off
REM Finishes the selected downloads, then runs extraction -> dataset -> plots -> scene previews.
call scripts\win\download_selected.bat || exit /b 1
call scripts\win\run_pipeline.bat || exit /b 1
