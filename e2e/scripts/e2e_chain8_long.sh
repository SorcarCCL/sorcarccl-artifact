#!/bin/bash
set -u
E2E=$(cd "$(dirname "$0")" && pwd)
cd /home/ubuntu
export CACHE=/home/ubuntu/nc_e2e_amp8   # REUSE warm cache from the 25-step run (no recompile)
export RUN_TIMEOUT=6000
export STEPS=120
export SEED=42
mkdir -p $CACHE
COMMON='--nmb 2 --layers 48 --repeat 224 --inner-seg 4 --in-layer-fam 0 --warmup 20'
run(){ arch=$1; bk=$2; tag=long_${arch}_${bk}
  echo "##### $(date -u) START $tag #####"
  bash "$E2E/e2e_launch.sh" "$E2E/train_10b_emitted.py" $bk $tag --arch $arch $COMMON
  echo "##### $(date -u) END $tag #####"
}
run llama overlay
run llama sorcar
run gpt   overlay
run gpt   sorcar
echo '##### LONG CHAIN COMPLETE #####'
