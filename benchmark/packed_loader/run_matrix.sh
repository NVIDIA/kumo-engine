#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run on a dedicated host: cache eviction affects every process on the machine.
set -euo pipefail

BENCH_ROOT=${BENCH_ROOT:-/opt/pr600}
BENCH_DATA=${BENCH_DATA:-/opt/dlami/nvme/pr600}
BENCH_PYTHON=${BENCH_PYTHON:-$BENCH_ROOT/env312/bin/python}
BENCH_RUNNER=${BENCH_RUNNER:-$BENCH_ROOT/scale-bench/kumo/run_e2e.py}
BENCH_OUTPUT=${BENCH_OUTPUT:-$BENCH_DATA/results}
BENCH_GRAPHS=${BENCH_GRAPHS:-commerce fraud}
BENCH_RUNGS=${BENCH_RUNGS:-100M 1B 10B}
BENCH_PREFETCH=${BENCH_PREFETCH:-2 4 8}
BENCH_WORKERS=${BENCH_WORKERS:-4}
BENCH_REPEATS=${BENCH_REPEATS:-3}
BENCH_STEPS=${BENCH_STEPS:-200}
BENCH_EPOCHS=${BENCH_EPOCHS:-2}
BENCH_MEMORY=${BENCH_MEMORY:-100G}
BENCH_BUCKET=${BENCH_BUCKET:?Set an authorized evidence destination}
BENCH_INPUT_ROOT=${BENCH_INPUT_ROOT:?Set the validated dataset root}
mkdir -p "$BENCH_OUTPUT"
export AWS_DEFAULT_REGION=us-west-2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0

for rung in $BENCH_RUNGS; do
    for graph in $BENCH_GRAPHS; do
        plan_args=()
        if [[ $graph == fraud ]]; then
            plan_args=(--plan-override training_job.tune_metric=loss)
        fi
        data="$BENCH_DATA/data/$graph/$rung"
        scratch="$BENCH_DATA/scratch/$graph-$rung"
        mkdir -p "$data" "$scratch"
        aws s3 sync "$BENCH_INPUT_ROOT/$graph/$rung/" \
            "$data/" --exclude '_eval/*' --only-show-errors
        test -f "$data/_VALIDATED.json"
        sha256sum "$data/manifest.json" "$data/_VALIDATED.json" \
            > "$BENCH_OUTPUT/$graph-$rung-inputs.sha256"
        # Preparation is excluded from transport/training comparisons.
        PYTHONPATH="$BENCH_ROOT/candidate/packages/kumo-core/src" \
            "$BENCH_PYTHON" "$BENCH_ROOT/profile_run.py" --runner "$BENCH_RUNNER" \
            --workers "$BENCH_WORKERS" --prefetch 2 \
            --profile-out "$BENCH_OUTPUT/prepare-$graph-$rung-profile" \
            --training-table-cache "$BENCH_DATA/frozen-tables/$graph-$rung.pkl" -- \
            --graph "$graph" --data "$data" \
            --scratch "$scratch" --out "$BENCH_OUTPUT/prepare-$graph-$rung" \
            --stages snapshot,tt --num-workers "$BENCH_WORKERS" \
            > "$BENCH_OUTPUT/prepare-$graph-$rung.log" 2>&1
        for prefetch in $BENCH_PREFETCH; do
            for repeat in $(seq 1 "$BENCH_REPEATS"); do
                versions='baseline candidate'
                if (( repeat % 2 == 0 )); then versions='candidate baseline'; fi
                for version in $versions; do
                    name="$graph-$rung-p$prefetch-r$repeat-$version"
                    output="$BENCH_OUTPUT/$name"
                    test ! -e "$output"
                    sync
                    echo 3 > /proc/sys/vm/drop_caches
                    set +e
                    systemd-run --unit="pr600-$(basename "$BENCH_OUTPUT")-$name" --wait --pipe --collect \
                        -p "MemoryMax=$BENCH_MEMORY" -p MemorySwapMax=0 \
                        -p RuntimeMaxSec=3600 -p Restart=no \
                        -p "WorkingDirectory=$BENCH_ROOT" \
                        env "PYTHONPATH=$BENCH_ROOT/$version/packages/kumo-core/src" \
                        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
                        CUDA_VISIBLE_DEVICES=0 \
                        "$BENCH_PYTHON" "$BENCH_ROOT/profile_run.py" \
                        --runner "$BENCH_RUNNER" --workers "$BENCH_WORKERS" \
                        --prefetch "$prefetch" --profile-out "$output-profile" \
                        --training-table-cache "$BENCH_DATA/frozen-tables/$graph-$rung.pkl" -- \
                        --graph "$graph" --data "$data" --scratch "$scratch" \
                        --out "$output" --stages fit --epochs "$BENCH_EPOCHS" \
                        --max-steps "$BENCH_STEPS" --max-val-steps 10 --max-test-steps 10 \
                        --batch-size 256 --hops 2 --fanout 16,8 \
                        --num-workers "$BENCH_WORKERS" --no-explain --seed 7 \
                        "${plan_args[@]}" \
                        > "$output.log" 2>&1
                    status=$?
                    set -e
                    printf '%s\n' "$status" > "$output.exit"
                    aws s3 sync "$BENCH_OUTPUT/" "$BENCH_BUCKET/results/" \
                        --exclude '*.ckpt' --only-show-errors
                    if (( status != 0 )); then
                        echo "Benchmark failed: $name (exit $status)" >&2
                        exit "$status"
                    fi
                done
            done
        done
    done
done
printf 'complete\n' > "$BENCH_OUTPUT/matrix.status"
aws s3 sync "$BENCH_OUTPUT/" "$BENCH_BUCKET/results/" --only-show-errors
