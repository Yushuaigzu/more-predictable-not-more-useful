#!/usr/bin/env bash
# Local only. A configured project alias and no literal credentials.
set -euo pipefail
umask 077
job=$1
alias_name=$2
workers=$3
shift 3
[[ "$job" =~ ^[0-9]{3,4}$ && -d code/idiolects ]]
[[ ! -L results && ! -L results/scoring_reports && ! -L results/scoring_reports/jobs && ! -L logs ]]
mkdir -p results/scoring_reports/jobs logs
mkdir "results/scoring_reports/jobs/$job"
printf '%s\t3-prep\tJ2\t-\t%s\tpublic-model-transfer\t%s\n' "$job" "$(date -u +%FT%TZ)" "$$" >"results/scoring_reports/jobs/$job/start"
finish_transfer(){
    local rc=$?
    printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$rc" > "results/scoring_reports/jobs/$job/end"
}
trap finish_transfer EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
(
 cd code/idiolects
 python3 -u -B -m second_judge.relay --job "$job" --alias "$alias_name" --workers "$workers" "$@"
) 2>&1 | python3 -B code/idiolects/scoring_log.py "logs/$job.log"
