#!/bin/bash
# starts launch.sh only if the end-to-end test ran to its end, scored finite numbers, saved, and the saved state loads again
cd "$(dirname "$0")/../.."; D=runs/rl_parts; L=$D/launch.log; say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $L; }
say "gate: waiting for the test"; until grep -q "PTEST EXIT" $D/ptest.log || ! tmux has-session -t ptest 2>/dev/null; do sleep 10; done
grep -q "PTEST EXIT 0" $D/ptest.log && grep -q "^DONE" $D/ptest.log && grep -q "^MILESTONE" $D/ptest.log && [ -s $D/ptest.pkl ] || { say "GATE CLOSED: the test failed, nothing started"; exit 1; }
source runs/ngcm_env.sh; export JAX_COMPILATION_CACHE_DIR=$PWD/$D/jaxcache
python - <<'P' || { say "GATE CLOSED: scores not finite or a part was never run long"; exit 1; }
import json, pickle, numpy as np
q = pickle.load(open("runs/rl_parts/ptest.pkl", "rb")); h = json.load(open("runs/rl_parts/ptest.json"))[-1]; n = [x for x in q["nodes"] if x.get("full") and np.isfinite(x.get("gr", np.nan))]; K = len(q["kinds"]) // 3
assert np.isfinite([h["J"], h["JR"], h["new"]]).all() and all(np.isfinite([x["J"], x["JR"], x["gr"]]).all() for x in n)
p = {k // K for x in n for k, _, _ in x["eq"]}; print("long runs with growth", len(n), "parts seen", p, "new years J", h["new"]); assert {1, 2} <= p
P
python runs/thp_off.py python -u scripts/discovery/rl_parts.py out=ptest few=1 test=1 rounds=2 cycles=1 > $D/presume.log 2>&1 && grep -q "resumed: cycle 1" $D/presume.log && grep -q "^DONE" $D/presume.log || { say "GATE CLOSED: the saved state does not load"; exit 1; }
say "gate open: test passed"; exec bash $D/launch.sh
