#!/bin/bash
# exec'd by gate.sh once the test of rl_parts.py has passed. One process at a time on GPU 5 (12-27: CUDA_ERROR_ILLEGAL_ADDRESS three times, each time while several of our jobs shared it, in the old code too).
# First the test of the reward by lead (rl_parts_lead.py: resume of the tested state, a cycle, 118 days); passed -> 48 h with it, failed -> 48 h with rl_parts.py. Stop cleanly after a cycle: touch runs/rl_parts/STOP
cd "$(dirname "$0")/../.."; D=runs/rl_parts; L=$D/launch.log; say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $L; }
source runs/ngcm_env.sh; export JAX_COMPILATION_CACHE_DIR=$PWD/$D/jaxcache
free() { u=$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader); for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$u" | cut -d, -f2); do [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || [ -z "$(ps -o user= -p $p)" ] || return 1; done; return 0; }
gpu() { until free; do say "GPU 5 is used by someone else: waiting"; sleep 600; done; }
run() { python runs/thp_off.py python -u scripts/discovery/$1.py "${@:2}"; }
S=rl_parts
for t in 1 2; do
  gpu; say "test of the reward by lead, try $t"; cp $D/ptest.pkl $D/ltest.pkl
  if run rl_parts_lead out=ltest few=1 test=1 rounds=1 cycles=2 > $D/ltest.log 2>&1 && grep -q "resumed: cycle 1" $D/ltest.log && grep -q "days 101-118 of the bare" $D/ltest.log && grep -q "^MILESTONE" $D/ltest.log && grep -q "^DONE" $D/ltest.log; then S=rl_parts_lead; break; fi
  grep -q ILLEGAL_ADDRESS $D/ltest.log && [ $t = 1 ] && { cp $D/ltest.log $D/ltest_fault.log; say "GPU fault, once more"; continue; }; break
done
[ $S = rl_parts_lead ] && say "reward by lead: test passed" || say "reward by lead: TEST FAILED, going on without it"
f=0
for try in $(seq 20); do
  [ -f $D/STOP ] && { say "STOP file"; exit 0; }
  gpu; c0=$(grep -c "simulated days$" $D/parts.log 2>/dev/null); say "48 h RL with $S, start $try"
  run $S out=parts hours=48 >> $D/parts.log 2>&1 && { say "48 h RL finished"; exit 0; }
  say "stopped with an error: $(grep -m1 -o 'CUDA_ERROR[A-Z_]*' <(tail -200 $D/parts.log) || grep -v 'cuda_' $D/parts.log | tail -1 | cut -c1-200)"
  [ "$(grep -c "simulated days$" $D/parts.log)" = "$c0" ] && f=$((f+1)) || f=0
  [ $f -ge 3 ] && { say "three failures in a row without a finished cycle: giving up"; exit 1; }; sleep 60
done
