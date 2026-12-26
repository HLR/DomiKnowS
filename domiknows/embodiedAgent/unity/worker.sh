#!/usr/bin/env bash
set -eu
: "${R:?Set R to the VirtualHome replay root}"
[[ "$1" =~ ^([0-9]|1[01])$ ]] || exit 2
if [[ "${2:-}" == --v19 ]]; then
    export VH_STAGE_VERSION=45 VH_ACTIONS=1 VH_SHELF_VIEW=1
    set -- "$1" --v15 "${3:-}"
fi
if [[ "${2:-}" == --v18 ]]; then
    touch "$R/virtualhome/fixture_slots.py" "$R/virtualhome/live_actions.py"
    export VH_STAGE_VERSION=44 VH_ACTIONS=1 VH_SHELF_VIEW=1
    set -- "$1" --v15 "${3:-}"
fi
if [[ "${2:-}" == --v17 ]]; then
    touch "$R/virtualhome/fixture_slots.py" "$R/virtualhome/live_actions.py"
    export VH_STAGE_VERSION=43 VH_ACTIONS=1 VH_SHELF_VIEW=1
    set -- "$1" --v15 "${3:-}"
fi
if [[ "${2:-}" == --v16 ]]; then
    export VH_SHELF_VIEW=1
    export VH_STAGE_VERSION=42
    set -- "$1" --v15 "${3:-}"
fi
adaptive=0
if [[ "${2:-}" == --v15 ]]; then adaptive=1;set -- "$1" --v14 "${3:-}"; fi
refined=0
if [[ "${2:-}" == --v14 ]]; then refined=1;set -- "$1" --v13 "${3:-}"; fi
controller=0
if [[ "${2:-}" == --v13 ]]; then controller=1;set -- "$1" --v12 "${3:-}"; fi
planner=0
if [[ "${2:-}" == --v12 ]]; then planner=1;set -- "$1" --v11 "${3:-}"; fi
revision=0
if [[ "${2:-}" == --v11 ]]; then revision=1;set -- "$1" --v10 "${3:-}"; fi
calibrated=0
if [[ "${2:-}" == --v10 ]]; then calibrated=1;set -- "$1" --v9 "${3:-}"; fi
historical=0
if [[ "${2:-}" == --v9 ]]; then historical=1;set -- "$1" --v8 "${3:-}"; fi
probe=0
if [[ "${2:-}" == --v8 ]]; then probe=1;set -- "$1" --v7 "${3:-}"; fi
repair=0
if [[ "${2:-}" == --v7 ]]; then repair=1;set -- "$1" --v6 "${3:-}"; fi
live=0
if [[ "${2:-}" == --v6 ]]; then live=1;set -- "$1" --v5 "${3:-}"; fi
out=instrumented12
extra=
stage="$R/vh12"
mounts=()
if [[ "${2:-}" == --prefix ]]; then out=prefix12; extra=--prefix; fi
if [[ "${2:-}" == --checks ]]; then out=checks14; extra=--checks; fi
if [[ "${2:-}" == --full ]]; then out=full14; extra=--full; fi
if [[ "${2:-}" == --reconstruct ]]; then out=reconstructed16; extra=--reconstruct; fi
if [[ "${2:-}" == --v2 || "${2:-}" == --v3 || "${2:-}" == --v4 || "${2:-}" == --v5 ]]; then
    out=reconstructed18
    extra="--reconstruct --v2"
    stage="$R/vh18"
    code="$stage/source/domiknows/embodiedAgent/unity"
    if [[ "$2" == --v3 ]]; then
        out=reconstructed20
        stage="$R/vh20"
        code="$stage"
        extra="--reconstruct --v2 --v3"
    elif [[ "$2" == --v5 ]]; then
        out=reconstructed24
        stage="$R/vh24"
        if [[ "$live" == 1 ]]; then stage="$R/vh28"; fi
        if [[ "$repair" == 1 ]]; then stage="$R/vh30"; fi
        if [[ "$probe" == 1 ]]; then stage="$R/vh32"; fi
        if [[ "$historical" == 1 ]]; then stage="$R/vh34"; fi
        if [[ "$calibrated" == 1 ]]; then
            stage="$R/vh35"
            mounts+=(-e VH_CALIBRATED=1)
            if [[ "$revision" == 1 ]]; then
                stage="$R/vh36"
                mounts+=(-e VH_MOUNTED=1)
                if [[ "$planner" == 1 ]]; then
                    stage="$R/vh37"
                    if [[ "$controller" == 1 ]]; then
                        stage="$R/vh38"
                        if [[ "$refined" == 1 ]]; then
                            stage="$R/vh39"
                            mounts+=(-e VH_REFINED=1 -e VH_SHELF_VIEW="${VH_SHELF_VIEW:-0}")
                            if [[ "$adaptive" == 1 ]]; then
                                stage="$R/vh41"
                                if [[ "${VH_STAGE_VERSION:-}" == 42 ]]; then stage="$R/vh42"; fi
                                if [[ "${VH_STAGE_VERSION:-}" == 43 || "${VH_STAGE_VERSION:-}" == 44 || "${VH_STAGE_VERSION:-}" == 45 ]]; then
                                    stage="$R/vh43"
                                    if [[ "$VH_STAGE_VERSION" == 44 || "$VH_STAGE_VERSION" == 45 ]]; then
                                        stage="$R/vh44"
                                        if [[ "$VH_STAGE_VERSION" == 45 ]]; then
                                            stage="$R/vh45"
                                            mounts+=(-e VH_REPLAY_RETRY="${VH_REPLAY_RETRY:-0}" -e VH_BASIN=1 -e VH_DETAIL="${VH_DETAIL:-0}")
                                            if [[ "${VH_METER:-0}" == 1 ]]; then
                                                touch "$R/virtualhome/metered_release.py"
                                                mounts+=(-e VH_METER=1 -v "$stage/metered_release.py":/app/virtualhome/metered_release.py:ro)
                                            fi
                                        fi
                                        mounts+=(-e VH_GEOMETRY=1 -e VH_WRIST="${VH_WRIST:-0}" -e VH_PREDECESSORS="${VH_PREDECESSORS:-0}")
                                    fi
                                    mounts+=(-e VH_NATIVE_CLOTHES="${VH_NATIVE_CLOTHES:-1}" -e VH_FIT=1 -v "$stage/fixture_slots.py":/app/virtualhome/fixture_slots.py:ro)
                                fi
                                mounts+=(-e VH_ADAPTIVE=1)
                            fi
                            if [[ "${VH_ACTIONS:-0}" == 1 ]]; then
                                mounts+=(-e VH_ACTIONS=1 -e VH_SELECTION="${VH_SELECTION:-0}" -v "$stage/live_actions.py":/app/virtualhome/live_actions.py:ro)
                                if [[ "${VH_SELECTION:-0}" == 1 ]]; then
                                    mounts+=(-e VH_INTERACTIONS="${VH_INTERACTIONS:-0}")
                                    mounts+=(-e VH_RECEIVERS="${VH_RECEIVERS:-0}")
                                    touch "$R/virtualhome/selection_routes.py"
                                    mounts+=(-v "$stage/selection_routes.py":/app/virtualhome/selection_routes.py:ro)
                                fi
                            fi
                        fi
                        mounts+=(-e VH_CONTROLLER=1 -e VH_NATIVE_APPLIANCES="${VH_NATIVE_APPLIANCES:-0}")
                    fi
                    mounts+=(-e VH_PLANNER=1 -e VH_REAPPROACH=1 -e VH_SIDE_APPROACH="${VH_SIDE_APPROACH:-0}")
                fi
            fi
        fi
        code="$stage"
        extra="--reconstruct --v2 --v3 --v4 --v5"
    elif [[ "$2" == --v4 ]]; then
        out=reconstructed22
        stage="$R/vh22"
        code="$stage"
        extra="--reconstruct --v2 --v3 --v4"
    fi
    mounts+=(-v "$code/validate.py":/app/virtualhome/validate12.py:ro
            -v "$code/proxies.py":/app/virtualhome/proxies.py:ro
            -v "$code/extensions.py":/app/virtualhome/extensions.py:ro)
fi
if [[ "${2:-}" == --short ]]; then out=short14; extra="--checks --short"; fi
jobs="$R/pending294.json"
workers=12
if [[ "${2:-}" == --v5 ]]; then
    mounts+=(-e VH_RECOVER=1)
    if [[ "${3:-}" == --appliance ]]; then
        jobs="$stage/appliance.json"
        workers=6
        out=appliance24
        mounts+=(-e VH_APPLIANCE_PROBE=1)
        extra="$extra --bounded --appliance"
    elif [[ "${3:-}" == --isolated ]]; then
        jobs="$stage/isolates.json"
        workers=6
        out=isolate24
        extra="$extra --bounded --isolated"
    elif [[ "${3:-}" == --bounded ]]; then
        jobs="$stage/prefixjobs.json"
        workers=6
        out=bounded24
        extra="$extra --bounded"
    fi
fi
if [[ "${3:-}" == --bounded && ( "$2" == --v3 || "$2" == --v4 ) ]]; then
    jobs="$stage/prefixjobs.json"
    workers=6
    out=bounded20
    if [[ "$2" == --v4 ]]; then out=bounded22; fi
    extra="$extra --bounded"
fi
if [[ "${3:-}" == --control && "$2" == --v4 ]]; then
    jobs="$stage/trialjobs.json"
    workers=1
    out=control22
    extra="$extra --control"
    mounts+=(-e VH_CONTROL=1)
fi
if [[ "$live" == 1 ]]; then
    out="${out/24/28}"
    out="${out/isolate28/isolated28}"
    mounts+=(-e VH_LIVE=1)
    if [[ "$repair" == 1 ]]; then
        touch "$R/virtualhome/fixture_reset.py"
        out="${out/28/30}"
        mounts+=(-e VH_FIXTURES=1 -v "$code/fixture_reset.py":/app/virtualhome/fixture_reset.py:ro)
    fi
    if [[ "${VH_REAPPROACH:-0}" == 1 ]]; then
        out="reroute_$out"
        mounts+=(-e VH_REAPPROACH=1)
    fi
fi
output_root="$R/virtualhome"
if [[ "$probe" == 1 ]]; then
    output_root="$stage/batch/virtualhome"
    mounts+=(-e VH_SWEEP_PROBE=1)
fi
mkdir -p "$output_root/$out"
for i in 1 2 3;do
docker run "${mounts[@]}" --network none --rm --pull=never --cpus=4 --memory=10g --user $(id -u):$(id -g) -e VH_TELEMETRY=/tmp/trace12.tsv -e HOME=/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -v "$R/virtualhome":/app/virtualhome:ro -v "$output_root/$out":/app/virtualhome/$out -v "$jobs":/app/pending294.json:ro -v "$stage/observation/Observer.dll":/app/virtualhome/legacy/exec_linux_07_01_Data/Managed/Observer.dll:ro -v "$stage/observation/Assembly-CSharp.dll":/app/virtualhome/legacy/exec_linux_07_01_Data/Managed/Assembly-CSharp.dll:ro -w /app --entrypoint /bin/bash sha256:90c8c650ddb38a07fd71304f41fbdc12f0b2f8beeca9f7da04a5122afd3c67b0 -c "export PATH=/opt/dominows/venv/bin:\$PATH; virtualhome/legacy/exec_linux_07_01.x86_64 -batchmode -nographics -http-port=8080 -logFile /app/virtualhome/$out/worker$1.log >/dev/null 2>&1 & sleep 5; python -u -m virtualhome.validate12 $1 $workers $extra" && exit 0
done
exit 1
