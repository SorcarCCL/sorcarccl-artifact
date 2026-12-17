#!/bin/bash
# 7-node E2E launcher for the 10B-TP family training scripts (venv 2_8).
# Usage: e2e_launch.sh <script.py> <backend> <tag> [extra args...]
#   <script.py> is a path inside this repository (e.g. e2e/scripts/train_10b_emitted.py);
#   backend in {baseline, overlay, sorcar}. Extra args forwarded (e.g. --nmb 8 --fuse).
set -u
SCRIPT=$1; BACKEND=$2; TAG=$3; shift 3
EXTRA="$*"
NNODES=7
# Cluster coordinates are env-overridable so the launcher survives CB
# rotation (private IPs change every reservation). Defaults track the
# live 7-node CB; export MASTER/WORKERS_STR/KEY/VENV to retarget.
MASTER=${MASTER:-<PRIV_IP>}
WORKERS_STR=${WORKERS_STR:-"<PRIV_IP> <PRIV_IP> <PRIV_IP> <PRIV_IP> <PRIV_IP> <PRIV_IP>"}
read -r -a WORKERS <<< "$WORKERS_STR"
KEY=${KEY:-/home/ubuntu/.ssh/cluster.pem}
VENV=${VENV:-/opt/aws_neuronx_venv_pytorch_2_8}
PORT=${PORT:-29500}
RUN_TIMEOUT=${RUN_TIMEOUT:-5400}   # per-run wall cap; bump for cold L=48 compile
STEPS=${STEPS:-30}
SEED=${SEED:-42}
CACHE=${CACHE:-/home/ubuntu/neuron_cache_e2e}
LOGD=/home/ubuntu/e2e_sweep/logs/${TAG}
mkdir -p "$LOGD" "$CACHE" /home/ubuntu/e2e_sweep

# sync this repository (problem registry + emitted candidates + script) to every worker
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RDST=${RDST:-/home/ubuntu/sorcarccl-artifact}
SCRIPT_REL=${SCRIPT#"$REPO"/}
for ip in "${WORKERS[@]}"; do
  ssh -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=8 ubuntu@$ip "mkdir -p $CACHE $RDST" 2>/dev/null
  rsync -aq --delete -e "ssh -i $KEY -o StrictHostKeyChecking=no" \
    --exclude .git --include 'overlayccl_core/***' --include 'results/***' --include 'data/***' \
    --include 'e2e/***' --exclude '*' "$REPO"/ ubuntu@$ip:"$RDST"/
done
[ "$REPO" = "$RDST" ] || rsync -aq --delete --exclude .git "$REPO"/ "$RDST"/
BN="$RDST/$SCRIPT_REL"

ENV="export PATH=$VENV/bin:/opt/amazon/efa/bin:/opt/aws/neuron/bin:\$PATH \
&& export FI_PROVIDER=efa && export FI_EFA_USE_DEVICE_RDMA=1 && export FI_EFA_FORK_SAFE=1 \
&& export PJRT_DEVICE=NEURON && export NEURON_RT_LOG_LEVEL=ERROR \
&& export NEURON_COMPILE_CACHE_URL=$CACHE \
&& export NEURON_RT_NUM_CORES=32 && export OMP_NUM_THREADS=1"
ARGS="--backend $BACKEND --steps $STEPS --seed $SEED $EXTRA"
TRUN="--nnodes=$NNODES --nproc_per_node=32 --rdzv_backend=c10d --rdzv_endpoint=${MASTER}:${PORT}"

echo "[e2e] $(date -u) launch $TAG backend=$BACKEND port=$PORT args=[$ARGS]"
NR=1
for ip in "${WORKERS[@]}"; do
  ssh -i $KEY -o StrictHostKeyChecking=no ubuntu@$ip \
    "$ENV && cd /home/ubuntu && timeout $RUN_TIMEOUT torchrun $TRUN --node_rank=$NR $BN $ARGS" \
    > "$LOGD/n${NR}.log" 2>&1 &
  NR=$((NR+1))
done
eval "$ENV"
cd /home/ubuntu
timeout $RUN_TIMEOUT torchrun $TRUN --node_rank=0 $BN $ARGS > "$LOGD/n0_master.log" 2>&1
RC=$?
echo "[e2e] $TAG master_rc=$RC $(date -u)"
wait
grep -h "RESULT_JSON" "$LOGD"/*.log 2>/dev/null | head -1
exit $RC
