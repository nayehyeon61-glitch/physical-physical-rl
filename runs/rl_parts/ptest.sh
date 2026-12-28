cd "$(dirname "$0")/../.."; source runs/ngcm_env.sh; export JAX_COMPILATION_CACHE_DIR=$PWD/runs/rl_parts/jaxcache; set -o pipefail
python runs/thp_off.py python -u scripts/discovery/rl_parts.py out=ptest few=1 test=1 rounds=2 cycles=1 > runs/rl_parts/ptest.log 2>&1; echo "PTEST EXIT $?" >> runs/rl_parts/ptest.log
