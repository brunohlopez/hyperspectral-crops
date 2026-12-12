@echo off
REM Why does Python exit at once? Real exit codes, step by step, plus recent Windows code-integrity blocks.
set "PY=%USERPROFILE%\miniconda3\envs\hsc\python.exe"
echo diagnosis %DATE% %TIME% > logs\diag_python.log
echo [1] bare interpreter (-I -S) >> logs\diag_python.log
"%PY%" -I -S -c "print('bare python ok')" >> logs\diag_python.log 2>&1
echo     exit %ERRORLEVEL% >> logs\diag_python.log
echo [2] with site-packages >> logs\diag_python.log
"%PY%" -c "print('site ok')" >> logs\diag_python.log 2>&1
echo     exit %ERRORLEVEL% >> logs\diag_python.log
echo [3] numpy >> logs\diag_python.log
"%PY%" -c "import numpy; print('numpy', numpy.__version__)" >> logs\diag_python.log 2>&1
echo     exit %ERRORLEVEL% >> logs\diag_python.log
echo [4] torch >> logs\diag_python.log
"%PY%" -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())" >> logs\diag_python.log 2>&1
echo     exit %ERRORLEVEL% >> logs\diag_python.log
echo [5] recent code-integrity events (Smart App Control / WDAC blocks) >> logs\diag_python.log
powershell -NoProfile -Command "Get-WinEvent -LogName 'Microsoft-Windows-CodeIntegrity/Operational' -MaxEvents 6 | Format-List TimeCreated,Id,Message" >> logs\diag_python.log 2>&1
echo [6] Smart App Control state >> logs\diag_python.log
powershell -NoProfile -Command "(Get-MpComputerStatus).SmartAppControlState" >> logs\diag_python.log 2>&1
type logs\diag_python.log
echo DIAGNOSIS DONE
