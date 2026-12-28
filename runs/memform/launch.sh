#!/bin/bash
# 12-28, agreed with the user: the RL stops after its cycle (state kept in runs/rl_parts/parts.pkl), then the trial of the memory form on GPU 5: a short GPU test first, then 118 days.
cd "$(dirname "$0")/../.."; D=runs/memform; L=$D/launch.log; say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $L; }
source runs/ngcm_env.sh; export JAX_COMPILATION_CACHE_DIR=$PWD/$D/jaxcache
free() { u=$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader); [ -z "$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$u")" ]; }
say "waiting for the end of the RL's cycle"
while tmux has-session -t rl-season 2>/dev/null; do sleep 10; done
rm -f runs/rl_parts/STOP; cp runs/rl_parts/parts.pkl $D/parts_at_stop.pkl; say "RL stopped, state copied"
until free; do say "GPU 5 is in use: waiting"; sleep 300; done
run() { python runs/thp_off.py python -u scripts/discovery/memory_form.py "$@"; }
say "GPU test"; run neq=1 days=3 batch=8 out=gtest > $D/gtest.log 2>&1 && grep -q "^DONE" $D/gtest.log || { say "GPU TEST FAILED"; exit 1; }
say "trial: bare + 4 equations, all arms, 118 days"; run neq=4 days=118 out=trial > $D/trial.log 2>&1 && say "trial finished" || say "TRIAL FAILED"
