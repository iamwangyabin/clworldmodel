#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install next to workspace/ in the private campaign directory on the GPU host.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=$PWD
suite=$1 method=$2 slot=$3 seed=$4 python=$5 bundle=$6
[[ $suite =~ ^(coom|atari|coinrun)$ && $method =~ ^(dv3|arrow|er|ewc|packnet|dream_rehearsal|awm|pwm)$ ]]
[[ $slot =~ ^s[0-2]$ && $seed =~ ^[0-9]+$ && $bundle =~ ^[a-zA-Z0-9_-]+\.bundle$ ]]
unit="$slot-$suite-$method"
run="$base/jobs/$unit"
bundle="$base/$bundle"
export PYTHONNOUSERSITE=1 GIT_TERMINAL_PROMPT=0 CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
# Keep a Python traceback on fatal native signals in the existing per-profile log.
export PYTHONFAULTHANDLER=1
exec 9>"$base/gpu.lock"
flock -n 9 || exit 75
[[ ! -e "$base/PAUSE" && ! -e "$run" && -x "$python" && -r "$bundle" ]]
# A delayed relay or an old dispatcher cannot launch a transferred unit.
/usr/bin/python3 -B - "$base/plan.json" "$unit" "$seed" <<'PYPLAN'
import json, sys
with open(sys.argv[1]) as stream:
    assignments = json.load(stream)
if sum(j["unit"] == sys.argv[2] and j["seed"] == int(sys.argv[3])
       and j["compute_dtype"] == "bfloat16" for j in assignments) != 1:
    raise SystemExit("Unit outside this host's active plan")
PYPLAN
cd "$base/workspace"
[[ $(git rev-parse HEAD) == f16c7184d4617d4ad2b7fe36a01ac3ddd063f5c7 ]]
[[ $(git remote get-url origin) == https://github.com/iamwangyabin/clworldmodel.git ]]
[[ $(git branch --show-current) == codex/paper-suite-bf16 ]]
[[ -z $(git status --porcelain) ]]
pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $pids ]] || exit 75
awk '/^MemAvailable:/ {ok=($2 >= 10*1024*1024)} END{exit !ok}' /proc/meminfo
df -Pk "$base" | awk 'NR==2 {ok=($4 >= 5*1024*1024)} END{exit !ok}'
mkdir -p "$base/jobs"
mkdir "$run"
finish() {
    local rc=$?
    date -u +%FT%TZ > "$run/ended"
    echo "$rc" > "$run/exit.tmp"
    mv "$run/exit.tmp" "$run/exit"
}
trap finish EXIT
echo "$$" > "$run/pid"
date -u +%FT%TZ > "$run/started"
for profile in smoke pilot; do
    echo "$profile" > "$run/phase"
    "$python" -B scripts/run_paper_suite.py --device cuda --compute-dtype bfloat16 --suite "$suite" --method "$method" \
        --profile "$profile" --seed "$seed" --output "$run/$profile" \
        --upstream-bundle "$bundle" > "$run/$profile.log" 2>&1
    test -s "$run/$profile/summary.json"
    test -s "$run/$profile/precision.json"
done
test -s "$run/pilot/inference.pt"
cd "$run"
sha256sum pilot/{manifest.json,updates.jsonl,boundaries.json,summary.json,inference.pt,precision.json} > SHA256SUMS
