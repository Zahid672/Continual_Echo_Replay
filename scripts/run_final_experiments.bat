@echo off
REM ======================================================================================
REM  run_final_experiments.bat - remaining experiments for the EAAI-26-27622 revision
REM
REM  A  Main comparison, both orders, all methods + POD distillation, with surface Dice,
REM     anatomical plausibility and saved final models               (about 5-6 h)
REM  B  Hyperparameter grids for EWC, LwF and POD, both orders; the setting is chosen on
REM     validation data by make_latex_tables.py                       (about 4 h)
REM  C  BBR with pixel-level class score, both orders, with new metrics (about 1 h)
REM  D  Three-task sequences with EchoNet-Dynamic, core methods + POD (about 5 h)
REM  E  Analysis of every folder and regeneration of revised_tables.tex
REM
REM  Stage-1 models are reused from cl_runs\_stage1. Results of the folders that are re-run
REM  are copied to cl_runs_backup first. Safe to stop with Ctrl+C and restart: finished runs
REM  of blocks B are skipped; blocks A, C and D re-run with --overwrite, so restart from the
REM  block that was interrupted if needed. Progress: cl_runs\log_final.txt
REM ======================================================================================
setlocal
cd /d "%~dp0.."
set PY=python continual_cardiac_seg.py
set BASE=--cache cl_cache --out cl_runs --val-every 100 --seeds 0,1,2,3,4
set REDO=%BASE% --overwrite --save-model
set LOG=cl_runs\log_final.txt
set ALL=finetune,ewc,lwf,pod,replay_random,replay_random_ws,replay_herding,replay_kcenter,replay_loss,replay_boundary,replay_boundary_bottom,replay_class,bbr,bbr_ws,joint
set CORE=finetune,ewc,lwf,pod,replay_random,replay_random_ws,bbr,joint

for %%F in (camus-cardiacnet cardiacnet-camus camus-cardiacnet_pixel cardiacnet-camus_pixel camus-cardiacnet-echonet echonet-cardiacnet-camus) do (
    if exist cl_runs\%%F if not exist cl_runs_backup\%%F xcopy /E /I /Q cl_runs\%%F cl_runs_backup\%%F >nul
)
echo [%date% %time%] final experiments started >> %LOG%

REM ---- A: main comparison with structural metrics --------------------------------------
call :run "A forward" "%REDO% --order camus,cardiacnet --methods %ALL%"
call :run "A reverse" "%REDO% --order cardiacnet,camus --methods %ALL%"

REM ---- B: baseline hyperparameter grids (defaults 1000 / 1 / 1 are in block A) ---------
REM   (written out per order: cmd FOR loops split items at commas)
call :run "B EWC 1e2 forward" "%BASE% --order camus,cardiacnet --methods ewc --lambda-ewc 100 --tag tune_ewc1e2"
call :run "B EWC 1e4 forward" "%BASE% --order camus,cardiacnet --methods ewc --lambda-ewc 10000 --tag tune_ewc1e4"
call :run "B EWC 1e5 forward" "%BASE% --order camus,cardiacnet --methods ewc --lambda-ewc 100000 --tag tune_ewc1e5"
call :run "B LwF 0.3 forward" "%BASE% --order camus,cardiacnet --methods lwf --lambda-lwf 0.3 --tag tune_lwf0.3"
call :run "B LwF 3 forward" "%BASE% --order camus,cardiacnet --methods lwf --lambda-lwf 3 --tag tune_lwf3"
call :run "B LwF 10 forward" "%BASE% --order camus,cardiacnet --methods lwf --lambda-lwf 10 --tag tune_lwf10"
call :run "B POD 0.3 forward" "%BASE% --order camus,cardiacnet --methods pod --lambda-pod 0.3 --tag tune_pod0.3"
call :run "B POD 3 forward" "%BASE% --order camus,cardiacnet --methods pod --lambda-pod 3 --tag tune_pod3"
call :run "B POD 10 forward" "%BASE% --order camus,cardiacnet --methods pod --lambda-pod 10 --tag tune_pod10"
call :run "B EWC 1e2 reverse" "%BASE% --order cardiacnet,camus --methods ewc --lambda-ewc 100 --tag tune_ewc1e2"
call :run "B EWC 1e4 reverse" "%BASE% --order cardiacnet,camus --methods ewc --lambda-ewc 10000 --tag tune_ewc1e4"
call :run "B EWC 1e5 reverse" "%BASE% --order cardiacnet,camus --methods ewc --lambda-ewc 100000 --tag tune_ewc1e5"
call :run "B LwF 0.3 reverse" "%BASE% --order cardiacnet,camus --methods lwf --lambda-lwf 0.3 --tag tune_lwf0.3"
call :run "B LwF 3 reverse" "%BASE% --order cardiacnet,camus --methods lwf --lambda-lwf 3 --tag tune_lwf3"
call :run "B LwF 10 reverse" "%BASE% --order cardiacnet,camus --methods lwf --lambda-lwf 10 --tag tune_lwf10"
call :run "B POD 0.3 reverse" "%BASE% --order cardiacnet,camus --methods pod --lambda-pod 0.3 --tag tune_pod0.3"
call :run "B POD 3 reverse" "%BASE% --order cardiacnet,camus --methods pod --lambda-pod 3 --tag tune_pod3"
call :run "B POD 10 reverse" "%BASE% --order cardiacnet,camus --methods pod --lambda-pod 10 --tag tune_pod10"

REM ---- C: pixel-level class score ----------------------------------------------------------
call :run "C forward pixel" "%REDO% --order camus,cardiacnet --methods bbr,bbr_ws,replay_class --class-score pixel --tag pixel"
call :run "C reverse pixel" "%REDO% --order cardiacnet,camus --methods bbr,bbr_ws,replay_class --class-score pixel --tag pixel"

REM ---- D: three-task sequences -------------------------------------------------------------
call :run "D camus-cardiacnet-echonet" "%REDO% --order camus,cardiacnet,echonet --methods %CORE%"
call :run "D echonet-cardiacnet-camus" "%REDO% --order echonet,cardiacnet,camus --methods %CORE%"

REM ---- E: analysis and tables --------------------------------------------------------------
for /d %%D in (cl_runs\*) do (
    if /i not "%%~nxD"=="_stage1" %PY% analyze --results "%%D" --reference bbr >> %LOG% 2>&1
)
python make_latex_tables.py --runs cl_runs --check cl_check --out revised_tables.tex >> %LOG% 2>&1
echo [%date% %time%] final experiments finished >> %LOG%
echo Finished. Tables: revised_tables.tex   Log: %LOG%
endlocal
goto :eof

:run
REM %1 = label, %2 = all arguments in one quoted string (cmd would split CALL arguments at commas)
set "NAME=%~1"
set "ARGS=%~2"
echo [%date% %time%] START %NAME% >> %LOG%
echo [%date% %time%] START %NAME%
%PY% run %ARGS% >> %LOG% 2>&1
if errorlevel 1 (
    echo [%date% %time%] FAILED %NAME% - see log >> %LOG%
    echo FAILED %NAME% - see %LOG%
) else (
    echo [%date% %time%] DONE %NAME% >> %LOG%
)
goto :eof
