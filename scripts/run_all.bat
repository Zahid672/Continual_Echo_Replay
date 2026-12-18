@echo off
REM ======================================================================================
REM  run_all.bat - full experiment grid for the EAAI-26-27622 revision
REM  Run from the repository root (the script changes to it) after "prepare" has built cl_cache.
REM  Blocks run in priority order. Finished runs (results.json present) are skipped, so the
REM  script can be stopped (Ctrl+C) and started again at any time.
REM  Progress and errors: cl_runs\log_run_all.txt
REM ======================================================================================
setlocal
cd /d "%~dp0.."
set PY=python continual_cardiac_seg.py
set COMMON=--cache cl_cache --out cl_runs --val-every 100 --seeds 0,1,2,3,4
set LOG=cl_runs\log_run_all.txt
if not exist cl_runs mkdir cl_runs

REM The earlier timing run used --val-every 300; keep it aside so it is not mixed into the tables.
if exist cl_runs\camus-cardiacnet\bbr\seed_0\results.json (
    if not exist cl_runs_timing mkdir cl_runs_timing
    move cl_runs\camus-cardiacnet\bbr\seed_0 cl_runs_timing\camus-cardiacnet_bbr_seed_0_valevery300 >nul
)

set ALL=finetune,ewc,lwf,replay_random,replay_random_ws,replay_herding,replay_kcenter,replay_loss,replay_boundary,replay_boundary_bottom,replay_class,bbr,bbr_ws,joint
set CORE=finetune,ewc,lwf,replay_random,replay_random_ws,bbr,joint

echo [%date% %time%] run_all started >> %LOG%

REM ---- Block 1: main comparison, both two-task orders ------------------------------------
call :run "B1 forward" "--order camus,cardiacnet --methods %ALL%"
call :run "B1 reverse" "--order cardiacnet,camus --methods %ALL%"

REM ---- Block 2: BBR with the pixel-level class score -------------------------------------
call :run "B2 forward pixel" "--order camus,cardiacnet --methods bbr,bbr_ws,replay_class --class-score pixel --tag pixel"
call :run "B2 reverse pixel" "--order cardiacnet,camus --methods bbr,bbr_ws,replay_class --class-score pixel --tag pixel"

REM ---- Block 3: three-task sequences with EchoNet-Dynamic --------------------------------
call :run "B3 camus-cardiacnet-echonet" "--order camus,cardiacnet,echonet --methods %CORE%"
call :run "B3 echonet-cardiacnet-camus" "--order echonet,cardiacnet,camus --methods %CORE%"

REM ---- Block 4: corruption factorial, CAMUS as source ------------------------------------
REM   priority only (selection on corrupted masks, clean replay targets): BBR only, because
REM   random selection does not use priorities; targets only; both; pixel-noise control (both)
for %%L in (3 5) do (
    call :run "B4 L%%L priority-only" "--order camus,cardiacnet --methods bbr --tag corr --corrupt-level %%L --corrupt-priority"
    call :run "B4 L%%L target-only" "--order camus,cardiacnet --methods bbr,replay_random --tag corr --corrupt-level %%L --corrupt-target"
    call :run "B4 L%%L both" "--order camus,cardiacnet --methods bbr,replay_random --tag corr --corrupt-level %%L --corrupt-priority --corrupt-target"
    call :run "B4 L%%L pixel both" "--order camus,cardiacnet --methods bbr,replay_random --tag corr --corrupt-level %%L --corrupt-kind pixel --corrupt-priority --corrupt-target"
)

REM ---- Block 5: corruption with CardiacNet as source -------------------------------------
for %%L in (3 5) do (
    call :run "B5 L%%L priority-only" "--order cardiacnet,camus --methods bbr --tag corr --corrupt-level %%L --corrupt-priority"
    call :run "B5 L%%L both" "--order cardiacnet,camus --methods bbr,replay_random --tag corr --corrupt-level %%L --corrupt-priority --corrupt-target"
)

REM ---- Block 6: memory size (800 is in Block 1) ------------------------------------------
for %%M in (25 50 100 200 400 1600) do (
    call :run "B6 memory %%M" "--order camus,cardiacnet --methods replay_random,replay_random_ws,bbr --memory %%M --tag mem%%M"
)

REM ---- Block 7: ablations ----------------------------------------------------------------
call :run "B7 no boundary head" "--order camus,cardiacnet --methods finetune,replay_random,bbr --lambda-b 0 --tag noboundary"
call :run "B7 alpha0 beta1" "--order camus,cardiacnet --methods bbr --alpha 0    --beta 1    --tag a0b1"
call :run "B7 alpha.25 beta.75" "--order camus,cardiacnet --methods bbr --alpha 0.25 --beta 0.75 --tag a25b75"
call :run "B7 alpha.5 beta.5" "--order camus,cardiacnet --methods bbr --alpha 0.5  --beta 0.5  --tag a50b50"
call :run "B7 alpha.75 beta.25" "--order camus,cardiacnet --methods bbr --alpha 0.75 --beta 0.25 --tag a75b25"
call :run "B7 alpha1 beta0" "--order camus,cardiacnet --methods bbr --alpha 1    --beta 0    --class-score pixel --tag a1b0pixel"
call :run "B7 patient cap 4" "--order camus,cardiacnet --methods bbr,replay_boundary --patient-cap 4 --tag cap4"
call :run "B7 tau 0" "--order camus,cardiacnet --methods bbr --tau 0 --tag tau0"
call :run "B7 tau 2" "--order camus,cardiacnet --methods bbr --tau 2 --tag tau2"

REM ---- Block 8: analysis of every result folder ------------------------------------------
for /d %%D in (cl_runs\*) do (
    if /i not "%%~nxD"=="_stage1" (
        echo [%date% %time%] analyze %%D >> %LOG%
        %PY% analyze --results "%%D" --reference bbr >> %LOG% 2>&1
    )
)

echo [%date% %time%] run_all finished >> %LOG%
echo run_all finished. See %LOG% and cl_runs\*\summary_table.csv
endlocal
goto :eof

:run
REM %1 = label, %2 = all arguments in one quoted string (cmd would split CALL arguments at commas)
set "NAME=%~1"
set "ARGS=%~2"
echo [%date% %time%] START %NAME% >> %LOG%
echo [%date% %time%] START %NAME%
%PY% run %COMMON% %ARGS% >> %LOG% 2>&1
if errorlevel 1 (
    echo [%date% %time%] FAILED %NAME% - see log >> %LOG%
    echo FAILED %NAME% - see %LOG%
) else (
    echo [%date% %time%] DONE %NAME% >> %LOG%
)
goto :eof
