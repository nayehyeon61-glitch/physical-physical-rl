#!/bin/bash
# 12-27, approved by the user: season forcing + heat budget (rl_parts_season.py). Waits for the first finished cycle of the 48 h run, stops it at that point, tests the new version on a copy of its state (one GPU job at a time),
# then goes on from the same state for what is left of the 48 h: with the new version if the test passed, else as before. Stop cleanly after a cycle: touch runs/rl_parts/STOP
cd "$(dirname "$0")/../.."; D=runs/rl_parts; L=$D/launch.log; say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $L; }
source runs/ngcm_env.sh; export JAX_COMPILATION_CACHE_DIR=$PWD/$D/jaxcache
free() { u=$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader); for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$u" | cut -d, -f2); do [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || [ -z "$(ps -o user= -p $p)" ] || return 1; done; return 0; }
gpu() { until free; do say "GPU 5 is used by someone else: waiting"; sleep 600; done; }
run() { python runs/thp_off.py python -u scripts/discovery/$1.py "${@:2}"; }
cyc() { grep -c "simulated days$" $D/parts.log 2>/dev/null; }
say "season: waiting for the ten rounds of the first cycle"
until grep -q "^round 10:" $D/parts.log 2>/dev/null; do tmux has-session -t rl-parts 2>/dev/null || { say "season: the run ended before that, nothing started"; exit 1; }; sleep 10; done
touch $D/STOP; say "season: asked the run to stop at the end of this cycle"; while tmux has-session -t rl-parts 2>/dev/null; do sleep 10; done; rm -f $D/STOP
[ -s $D/parts.pkl ] || { say "season: no saved state, nothing started"; exit 1; }
C=$(python -c "import pickle; print(pickle.load(open('$D/parts.pkl','rb'))['cy'])"); cp $D/parts.pkl $D/parts_before_season.pkl; S=rl_parts_lead
for t in 1 2; do
  gpu; say "season: GPU test, try $t (from cycle $C)"; cp $D/parts.pkl $D/stest.pkl
  if run rl_parts_season out=stest test=1 rounds=1 cycles=$((C+1)) > $D/stest.log 2>&1 && grep -q "carried over" $D/stest.log && grep -q "^MILESTONE" $D/stest.log && grep -q "^DONE" $D/stest.log && CUDA_VISIBLE_DEVICES= python -c "
import pickle, numpy as np
q = pickle.load(open('$D/stest.pkl', 'rb')); K = q['kinds']; n = [x for x in q['nodes'] if any(K[k][0] == 8 for k, _, _ in x['eq'])]; assert n and len(K) == 5184; assert all(np.isfinite(x['JR']) for x in q['nodes']); print('season equations run:', len(n), 'J', [round(float(x['J']), 3) for x in n])" >> $L 2>&1; then S=rl_parts_season; break; fi
  grep -q ILLEGAL_ADDRESS $D/stest.log && [ $t = 1 ] && { cp $D/stest.log $D/stest_fault.log; say "GPU fault, once more"; continue; }; break
done
[ $S = rl_parts_season ] && say "season: test passed" || say "season: TEST FAILED, going on as before"
f=0
for try in $(seq 20); do
  [ -f $D/STOP ] && { say "STOP file"; exit 0; }
  gpu; c0=$(cyc); say "48 h RL goes on with $S, start $try"
  run $S out=parts hours=48 >> $D/parts.log 2>&1 && { say "48 h RL finished"; exit 0; }
  say "stopped with an error: $(grep -m1 -o 'CUDA_ERROR[A-Z_]*' <(tail -200 $D/parts.log) || grep -v 'cuda_' $D/parts.log | tail -1 | cut -c1-200)"
  [ "$(cyc)" = "$c0" ] && f=$((f+1)) || f=0; [ $f -ge 3 ] && { say "three failures in a row without a finished cycle: giving up"; exit 1; }; sleep 60
done
