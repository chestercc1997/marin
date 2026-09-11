#!/usr/bin/env bash
# Source after setting MARIN_ROOT from the entrypoint's own location.
if [[ -z ${MARIN_ROOT:-} ]]; then
  MARIN_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
elif [[ $MARIN_ROOT != /* ]]; then
  MARIN_ROOT=$(cd -- "$MARIN_ROOT" && pwd)
fi
MARIN_CHECKPOINT_ROOT=${MARIN_CHECKPOINT_ROOT:-"$MARIN_ROOT/checkpoints"}
if [[ $MARIN_CHECKPOINT_ROOT != /* ]]; then
  MARIN_CHECKPOINT_ROOT="$MARIN_ROOT/$MARIN_CHECKPOINT_ROOT"
fi
MARIN_ENV=${MARIN_ENV:-"$MARIN_ROOT/envs/marin-v100-jax052"}
if [[ $MARIN_ENV != /* ]]; then
  MARIN_ENV="$MARIN_ROOT/$MARIN_ENV"
fi
MARIN_CLUSTER_CONFIG=${MARIN_CLUSTER_CONFIG:-"$MARIN_ROOT/training/configs/V100_32GPU_CLUSTER.json"}
if [[ $MARIN_CLUSTER_CONFIG != /* ]]; then
  MARIN_CLUSTER_CONFIG="$MARIN_ROOT/$MARIN_CLUSTER_CONFIG"
fi
export MARIN_ROOT MARIN_CHECKPOINT_ROOT MARIN_ENV MARIN_CLUSTER_CONFIG
