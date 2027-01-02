#!/usr/bin/env bash
# Sync BloodChonk to DGX Sparks and build/test natively on ARM64 + GB10 sm_121a.
set -euo pipefail

LOCAL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPARKS=(willow magnolia cypress maple)

sync_one() {
  local h="$1"
  ssh -o BatchMode=yes "$h" "mkdir -p ~/bloodchonk/cuda/build"
  (cd "$LOCAL_ROOT" && tar -cf - *.blood cuda/*.cu cuda/*.cuh scripts/shard_tp4.py scripts/ring_cp.py tests/*.py tests/*.cu tests/fresh_prompts.json) \
    | ssh -o BatchMode=yes "$h" "tar -C ~/bloodchonk -xf -"
}

# A bare "wait" discards background errors. Check every node, even on failure.
wait_all() {
  local failed=0 pid
  for pid in "${jobs_to_wait[@]}"; do
    if ! wait "$pid"; then failed=1; fi
  done
  jobs_to_wait=()
  return "$failed"
}

jobs_to_wait=()
sync_all() {
  for h in "${SPARKS[@]}"; do
    sync_one "$h" &
    jobs_to_wait+=($!)
  done
  wait_all
}

# Use the same per-file compilation and fixed link order on every rank.
build_one() {
  ssh -o BatchMode=yes "$1" 'bash -s' <<'EOF'
set -euo pipefail
export PATH="$HOME/.blood/bin:/usr/local/cuda/bin:$PATH" LC_ALL=C
cd ~/bloodchonk
mkdir -p cuda/build
objects=()
jobs_to_wait=()
for unit in fabric mem resid dense gdp attn moe; do
  objects+=("cuda/build/$unit.o")
  nvcc -O3 -arch=sm_121a -Xcompiler -fPIC -Xptxas -v -c "cuda/bc_$unit.cu" -o "cuda/build/$unit.o" &
  jobs_to_wait+=($!)
done
# Never link a stale object when any of the parallel compiles failed.
failed=0
for pid in "${jobs_to_wait[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
if ((failed)); then exit 1; fi
nvcc -arch=sm_121a -shared "${objects[@]}" -o cuda/build/libbloodchonk_cuda.so -libverbs -lcudart
blood build --release -o bloodchonk_bin
echo "[$(hostname)] BUILD_OK"
EOF
}

cmd="${1:-sync}"
shift || true

case "$cmd" in
  sync)
    sync_all
    echo "Synced BloodChonk to all 4 Sparks."
    ;;
  build-willow)
    sync_one willow
    build_one willow
    ;;
  test-kernels)
    sync_one willow
    # Optional absolute path to a remote Python with NumPy.
    TEST_PYTHON="$(printf '%q' "${BLOODCHONK_TEST_PYTHON:-python3}")"
    ssh -o BatchMode=yes willow "bash -s" <<EOF
set -euo pipefail
export PATH="\$HOME/.blood/bin:/usr/local/cuda/bin:\$PATH"
export LD_LIBRARY_PATH="\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}"
cd ~/bloodchonk
$TEST_PYTHON tests/test_kernels.py
$TEST_PYTHON tests/test_draft.py
nvcc -O3 -std=c++17 -arch=sm_121a tests/test_unpack.cu -o cuda/build/test_unpack
./cuda/build/test_unpack
nvcc -O3 -std=c++17 -arch=sm_121a tests/test_sparse_down.cu cuda/bc_mem.cu -o cuda/build/test_sparse_down
./cuda/build/test_sparse_down
nvcc -O3 -std=c++17 -arch=sm_121a tests/test_index_bounds.cu -o cuda/build/test_index_bounds
./cuda/build/test_index_bounds
EOF
    ;;
  build-blood)
    sync_all
    for h in "${SPARKS[@]}"; do
      ssh -o BatchMode=yes "$h" 'export PATH="$HOME/.blood/bin:$PATH"; cd ~/bloodchonk && blood build --release -o bloodchonk_bin && echo "[$(hostname)] BLOOD_BUILD_OK"' &
      jobs_to_wait+=($!)
    done
    wait_all
    ;;
  build)
    sync_all
    for h in "${SPARKS[@]}"; do
      build_one "$h" &
      jobs_to_wait+=($!)
    done
    wait_all
    ;;
  fabric-test|test-reductions|bench|prefill|state-test|replay)
    # Quote on the remote side as well, including arbitrary benchmark text.
    MODE=$cmd
    case "$MODE" in
      fabric-test|test-reductions)
        PORT="${1:-29555}"
        set --
        ;;
      bench)
        PROMPT="${1:-Explain in 2 sentences why running a 422-billion-parameter MoE model across 4 DGX Sparks in Blood + CUDA is awesome.}"
        PORT="${6:-29556}"
        set -- "$PROMPT" "${2:-64}" "${3:-fp8}" "${4:-1}" "${5:-8192}"
        ;;
      prefill|state-test)
        PORT="${4:-29558}"
        set -- "${1:-fp8}" "${2:-1}" "${3:-16384}"
        ;;
      replay)
        PORT="${6:-29559}"
        set -- "${1:-256}" "${2:-2}" "${3:-1}" "${4:-fp8}" "${5:-131072}" "${7:-standard}"
        ;;
    esac
    MASTER_IP="192.168.1.113"
    for idx in 0 1 2 3; do
      h="${SPARKS[$idx]}"
      case "$MODE" in
        fabric-test) printf -v remote_cmd '%q ' ./bloodchonk_bin "$MODE" "$idx" 4 "$MASTER_IP" "$PORT" ;;
        test-reductions) printf -v remote_cmd '%q ' python3 tests/test_fabric.py "$idx" "$MASTER_IP" "$PORT" ;;
        *)
          printf -v args '%q ' "$idx" 4 "$MASTER_IP" "$PORT" "$@"
          remote_cmd="./bloodchonk_bin $MODE \$HOME/model-lab-data/models/nemochonk-tp4 \$HOME/model-lab-data/models/nemochonk-tp4/tekken.json $args"
          ;;
      esac
      ssh -n -o BatchMode=yes "$h" "export LD_LIBRARY_PATH=\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}; cd ~/bloodchonk && $remote_cmd" &
      jobs_to_wait+=($!)
    done
    wait_all
    ;;
  serve)
    HTTP_PORT="${1:-18095}"
    MODE="${2:-fp8}"
    MTP="${3:-1}"
    MAX_CTX="${4:-32768}"
    FPORT="${5:-29557}"
    MASTER_IP="192.168.1.113"
    for idx in 0 1 2 3; do
      h="${SPARKS[$idx]}"
      launch_args=("$idx" 4 "$MASTER_IP" "$FPORT" 127.0.0.1 "$HTTP_PORT" "$MODE" "$MTP" "$MAX_CTX")
      if [[ -n "${6:-}" ]]; then launch_args+=("$6"); fi
      if [[ -n "${7:-}" ]]; then
        if [[ -z "${6:-}" ]]; then echo "Specify histories before overflow MiB" >&2; exit 2; fi
        launch_args+=("$7")
      fi
      if [[ -n "${8:-}" ]]; then
        if [[ -z "${7:-}" ]]; then echo "Specify overflow MiB before idle delay" >&2; exit 2; fi
        launch_args+=("$8")
      fi
      printf -v args '%q ' "${launch_args[@]}"
      printf -v remote_cmd '%q' "export LD_LIBRARY_PATH=\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}; cd ~/bloodchonk && exec ./bloodchonk_bin serve \$HOME/model-lab-data/models/nemochonk-tp4 \$HOME/model-lab-data/models/nemochonk-tp4/tekken.json $args"
      ssh -n -o BatchMode=yes "$h" "mkdir -p ~/model-lab-data/logs || exit 1
        nohup setsid bash -c $remote_cmd > ~/model-lab-data/logs/bloodchonk_serve.log 2>&1 < /dev/null &" &
      jobs_to_wait+=($!)
    done
    wait_all
    echo "Launching BloodChonk on 4 Sparks. See ~/model-lab-data/logs/bloodchonk_serve.log on each Spark."
    echo "Check readiness on Willow with curl -fsS http://127.0.0.1:$HTTP_PORT/health"
    ;;
  stop-serve)
    # Match the installed binary and its command, never a shell containing the pattern.
    for h in "${SPARKS[@]}"; do
      ssh -o BatchMode=yes "$h" 'bash -s' <<'EOF' &
set -euo pipefail
pids=$(pgrep -u "$USER" -x bloodchonk_bin) || test "$?" = 1
for pid in $pids; do
  [[ "$(readlink "/proc/$pid/cwd")" == "$HOME/bloodchonk" ]] || continue
  mapfile -d '' -t args < "/proc/$pid/cmdline"
  [[ "${args[0]##*/}" == bloodchonk_bin && "${args[1]:-}" == serve ]] || continue
  kill -TERM "$pid"
  while kill -0 "$pid" 2>/dev/null; do sleep 0.1; done
  echo "[$(hostname)] stopped server PID $pid"
done
EOF
      jobs_to_wait+=($!)
    done
    wait_all
    ;;
  *)
    echo "Usage: $0 {sync|build-willow|test-kernels|build-blood|build|fabric-test|test-reductions|bench|prefill|state-test|replay|serve|stop-serve}"
    echo "serve [HTTP_PORT] [fp8|bf16] [MTP] [CONTEXT] [FABRIC_PORT] [HISTORIES] [OVERFLOW_MIB] [IDLE_MS]"
    exit 2
    ;;
esac
