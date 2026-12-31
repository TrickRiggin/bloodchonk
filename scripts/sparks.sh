#!/usr/bin/env bash
# Sync /home/austin/AI/bloodchonk to DGX Sparks and build/test natively on ARM64 + GB10 sm_121a.
set -euo pipefail

LOCAL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPARKS=(willow magnolia cypress maple)

CUDA_SRCS="cuda/bc_fabric.cu cuda/bc_mem.cu cuda/bc_resid.cu cuda/bc_dense.cu cuda/bc_gdp.cu cuda/bc_attn.cu cuda/bc_moe.cu"

sync_one() {
  local h="$1"
  ssh -o BatchMode=yes "$h" "mkdir -p ~/bloodchonk/cuda/build"
  tar -C "$LOCAL_ROOT" --exclude='.git' --exclude='ref' --exclude='cuda/build' --exclude='__pycache__' --exclude='bloodchonk_bin' -cf - . \
    | ssh -o BatchMode=yes "$h" "tar -C ~/bloodchonk -xf -"
}

cmd="${1:-sync}"
shift || true

case "$cmd" in
  sync)
    for h in "${SPARKS[@]}"; do sync_one "$h" & done
    wait
    echo "Synced /home/austin/AI/bloodchonk to all 4 Sparks."
    ;;
  build-willow)
    sync_one willow
    ssh -o BatchMode=yes willow "bash -s" <<EOF
set -euo pipefail
export PATH="\$HOME/.blood/bin:/usr/local/cuda/bin:\$PATH"
cd ~/bloodchonk
mkdir -p cuda/build
nvcc -O3 -arch=sm_121a -Xcompiler -fPIC -shared -Xptxas -v \
  $CUDA_SRCS -o cuda/build/libbloodchonk_cuda.so -libverbs -lcudart
blood build --release -o bloodchonk_bin
echo "[willow] BUILD_OK"
EOF
    ;;
  test-kernels)
    sync_one willow
    ssh -o BatchMode=yes willow "bash -s" <<EOF
set -euo pipefail
export PATH="\$HOME/.blood/bin:/usr/local/cuda/bin:\$PATH"
export LD_LIBRARY_PATH="\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}"
cd ~/bloodchonk
python3 tests/test_kernels.py
EOF
    ;;
  build-blood)
    for h in "${SPARKS[@]}"; do sync_one "$h" & done
    wait
    for h in "${SPARKS[@]}"; do
      ssh -o BatchMode=yes "$h" 'export PATH="$HOME/.blood/bin:$PATH"; cd ~/bloodchonk && blood build --release -o bloodchonk_bin && echo "[$(hostname)] BLOOD_BUILD_OK"' &
    done
    wait
    ;;
  build)
    for h in "${SPARKS[@]}"; do sync_one "$h" & done
    wait
    for h in "${SPARKS[@]}"; do
      ssh -o BatchMode=yes "$h" "bash -s" <<EOF &
set -euo pipefail
export PATH="\$HOME/.blood/bin:/usr/local/cuda/bin:\$PATH"
cd ~/bloodchonk
mkdir -p cuda/build
nvcc -O3 -arch=sm_121a -Xcompiler -fPIC -shared -Xptxas -v \
  $CUDA_SRCS -o cuda/build/libbloodchonk_cuda.so -libverbs -lcudart
blood build --release -o bloodchonk_bin
echo "[\$(hostname)] BUILD_OK"
EOF
    done
    wait
    ;;
  fabric-test)
    PORT="${1:-29555}"
    MASTER_IP="192.168.1.113"
    PIDS=()
    for idx in 0 1 2 3; do
      h="${SPARKS[$idx]}"
      ssh -o BatchMode=yes "$h" "export LD_LIBRARY_PATH=\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}; cd ~/bloodchonk && ./bloodchonk_bin fabric-test $idx 4 $MASTER_IP $PORT" &
      PIDS+=($!)
    done
    FAIL=0
    for p in "${PIDS[@]}"; do
      if ! wait "$p"; then FAIL=1; fi
    done
    exit "$FAIL"
    ;;
  bench)
    PROMPT="${1:-Explain in 2 sentences why running a 422-billion-parameter MoE model across 4 DGX Sparks in Blood + CUDA is awesome.}"
    MAX_NEW="${2:-64}"
    MODE="${3:-fp8}"
    MTP="${4:-1}"
    MAX_CTX="${5:-8192}"
    PORT="${6:-29556}"
    MASTER_IP="192.168.1.113"
    PROMPT_Q="$(printf '%q' "$PROMPT")"
    PIDS=()
    for idx in 0 1 2 3; do
      h="${SPARKS[$idx]}"
      ssh -o BatchMode=yes "$h" "export LD_LIBRARY_PATH=\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}; cd ~/bloodchonk && ./bloodchonk_bin bench \$HOME/model-lab-data/models/nemochonk-tp4 \$HOME/model-lab-data/models/nemochonk-tp4/tekken.json $idx 4 $MASTER_IP $PORT $PROMPT_Q $MAX_NEW $MODE $MTP $MAX_CTX" &
      PIDS+=($!)
    done
    FAIL=0
    for p in "${PIDS[@]}"; do
      if ! wait "$p"; then FAIL=1; fi
    done
    exit "$FAIL"
    ;;
  prefill)
    MODE="${1:-fp8}"
    MTP="${2:-1}"
    MAX_CTX="${3:-16384}"
    PORT="${4:-29558}"
    MASTER_IP="192.168.1.113"
    PIDS=()
    for idx in 0 1 2 3; do
      h="${SPARKS[$idx]}"
      ssh -o BatchMode=yes "$h" "export LD_LIBRARY_PATH=\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}; cd ~/bloodchonk && ./bloodchonk_bin prefill \$HOME/model-lab-data/models/nemochonk-tp4 \$HOME/model-lab-data/models/nemochonk-tp4/tekken.json $idx 4 $MASTER_IP $PORT $MODE $MTP $MAX_CTX" &
      PIDS+=($!)
    done
    FAIL=0
    for p in "${PIDS[@]}"; do
      if ! wait "$p"; then FAIL=1; fi
    done
    exit "$FAIL"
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
      ssh -n -o BatchMode=yes "$h" "setsid bash -c 'export LD_LIBRARY_PATH=\$HOME/bloodchonk/cuda/build:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}; cd ~/bloodchonk && exec ./bloodchonk_bin serve \$HOME/model-lab-data/models/nemochonk-tp4 \$HOME/model-lab-data/models/nemochonk-tp4/tekken.json $idx 4 $MASTER_IP $FPORT 127.0.0.1 $HTTP_PORT $MODE $MTP $MAX_CTX' > /tmp/bloodchonk_serve.log 2>&1 < /dev/null &" &
    done
    wait
    echo "Started BloodChonk 422B OpenAI server on willow:127.0.0.1:$HTTP_PORT (logs: /tmp/bloodchonk_serve.log on each Spark)"
    ;;
  stop-serve)
    for h in "${SPARKS[@]}"; do
      ssh -o BatchMode=yes "$h" "pkill -f 'bloodchonk_bin serve' 2>/dev/null || true" &
    done
    wait
    echo "Stopped BloodChonk servers on all 4 Sparks."
    ;;
  *)
    echo "Usage: $0 {sync|build-willow|test-kernels|build|fabric-test|bench|serve|stop-serve}"
    exit 2
    ;;
esac
