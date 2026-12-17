#!/bin/bash
set -u
E2E=$(cd "$(dirname "$0")" && pwd)
cd /home/ubuntu
export CACHE=/home/ubuntu/nc_e2e_amp8
export RUN_TIMEOUT=6000
export STEPS=25
export SEED=42
rm -rf $CACHE; mkdir -p $CACHE
COMMON='--nmb 2 --layers 48 --repeat 224 --inner-seg 4 --in-layer-fam 0 --warmup 5'
run(){ arch=$1; bk=$2; tag=amp8_${arch}_${bk}
  echo "##### $(date -u) START $tag #####"
  bash "$E2E/e2e_launch.sh" "$E2E/train_10b_emitted.py" $bk $tag --arch $arch $COMMON
  echo "##### $(date -u) END $tag #####"
}
run llama overlay
run llama sorcar
run gpt   overlay
run gpt   sorcar
echo '##### CHAIN COMPLETE #####'
