@echo off
REM ======================================================================================
REM  finish_experiments.bat - last items before the write-up (about 40 min)
REM   1. extend the EWC grid (10^6, 10^7): 10^5 was the edge of the previous grid
REM   2. render the qualitative figures from the saved final models (seed 0, both orders)
REM   3. re-analyse and regenerate revised_tables.tex
REM ======================================================================================
setlocal
cd /d "%~dp0.."
set PY=python continual_cardiac_seg.py
set BASE=--cache cl_cache --out cl_runs --val-every 100 --seeds 0,1,2,3,4
set LOG=cl_runs\log_finish.txt
echo [%date% %time%] finish started >> %LOG%
call :run "EWC 1e6 forward" "%BASE% --order camus,cardiacnet --methods ewc --lambda-ewc 1000000 --tag tune_ewc1e6"
call :run "EWC 1e7 forward" "%BASE% --order camus,cardiacnet --methods ewc --lambda-ewc 10000000 --tag tune_ewc1e7"
call :run "EWC 1e6 reverse" "%BASE% --order cardiacnet,camus --methods ewc --lambda-ewc 1000000 --tag tune_ewc1e6"
call :run "EWC 1e7 reverse" "%BASE% --order cardiacnet,camus --methods ewc --lambda-ewc 10000000 --tag tune_ewc1e7"
echo [%date% %time%] figures >> %LOG%
python make_figures.py --runs cl_runs --cache cl_cache --out figures_revised --seed 0 >> %LOG% 2>&1
for /d %%D in (cl_runs\*) do (
    if /i not "%%~nxD"=="_stage1" %PY% analyze --results "%%D" --reference bbr >> %LOG% 2>&1
)
python make_latex_tables.py --runs cl_runs --check cl_check --out revised_tables.tex >> %LOG% 2>&1
echo [%date% %time%] finish done >> %LOG%
echo Done. Tables: revised_tables.tex   Figures: figures_revised\   Log: %LOG%
endlocal
goto :eof

:run
set "NAME=%~1"
set "ARGS=%~2"
echo [%date% %time%] START %NAME% >> %LOG%
echo [%date% %time%] START %NAME%
%PY% run %ARGS% >> %LOG% 2>&1
if errorlevel 1 (
    echo [%date% %time%] FAILED %NAME% - see log >> %LOG%
    echo FAILED %NAME% - see %LOG%
)
goto :eof
