#!/usr/bin/env bash
# Usage at WORK root: nohup bash code/idiolects/scripts/scoring_job.sh JOB STAGE MODEL GPUS MODE [ARGS...] </dev/null >/dev/null 2>&1 &
set -euo pipefail
umask 077
job="$1" stage="$2" mid="$3" devices="$4" mode="$5"; shift 5
[[ "$job" =~ ^[0-9]{3,4}$ && "$devices" =~ ^([0-9]+(,[0-9]+)*|-)$ ]]
[[ -d code/idiolects && -d data/scores ]]
[[ ! -L results && ! -L results/scoring_reports && ! -L results/scoring_reports/jobs && ! -L logs && ! -L runtime ]]
mkdir -p results/scoring_reports/jobs logs runtime
mkdir "results/scoring_reports/jobs/$job"
start="$(date -u +%FT%TZ)"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$job" "$stage" "$mid" "$devices" "$start" "$mode" "$$" >"results/scoring_reports/jobs/$job/start"
finish_job() {
    local rc=$?
    printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$rc" >"results/scoring_reports/jobs/$job/end"
    ( python3 -B code/idiolects/scripts/scoring_jobs.py ) || true
}
trap finish_job EXIT
python3 -B code/idiolects/scripts/scoring_jobs.py
(
    set -euo pipefail
    source code/idiolects/scripts/scoring_env.sh
    export GPU_INDEX="$devices" SCORING_JOB="$job"
    cd code/idiolects
    case "$mode" in
        offline) python -B -m unittest -v graph_notes.test_offline ;;
        smoke) START_AT="${1:-M1}" THROUGH="$mid" bash scripts/graph_notes_smoke.sh ;;
        *) python -B -m "$mode" "$@" ;;
    esac
) 2>&1 | python3 -B code/idiolects/scoring_log.py "logs/$job.log"
