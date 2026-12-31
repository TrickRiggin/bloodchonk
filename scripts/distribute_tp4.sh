#!/usr/bin/env bash
# Shard mistralai/NemoChonk-Flash-422B-A24B-Preview on magnolia into 4 TP4 packs
# (~63 GiB each) and distribute over the 200GbE RoCE ring to willow, cypress, and maple.
set -euo pipefail

MODEL_DIR="\$HOME/model-lab-data/models/NemoChonk-Flash-422B-A24B-Preview"
PACK_DIR="\$HOME/model-lab-data/models/nemochonk-tp4"

cmd="${1:-all}"

# A single wait with multiple PIDs reports only the last command's status.
# Check senders first: if one fails, its receiver can be waiting for another
# file. Close only this script's remaining transfer jobs before returning.
wait_for_transfers() {
  local pid rc peer
  for pid in "$@"; do
    if wait "$pid"; then
      continue
    else
      rc=$?
    fi
    echo "TP4 transfer job $pid failed (status $rc)" >&2
    for peer in $(jobs -pr); do
      if ! kill -TERM "$peer" 2>/dev/null && kill -0 "$peer" 2>/dev/null; then
        echo "Failed to stop transfer job $peer" >&2
      fi
    done
    wait
    return "$rc"
  done
}

run_shard() {
  echo "=== [1/2] Sharding 258.3 GB checkpoint -> 4 TP4 packs on magnolia ==="
  ssh -o BatchMode=yes magnolia 'bash -s' <<'EOF'
set -euo pipefail
PY=python3
for p in "$HOME/model-lab-data/venvs"/*/bin/python3; do
  if [ -x "$p" ] && "$p" -c "import numpy" 2>/dev/null; then PY="$p"; break; fi
done
echo "Using python: $PY"
"$PY" ~/bloodchonk/scripts/shard_tp4.py \
  --model-dir "$HOME/model-lab-data/models/NemoChonk-Flash-422B-A24B-Preview" \
  --out-dir "$HOME/model-lab-data/models/nemochonk-tp4" \
  --tp 4
cp "$HOME/model-lab-data/models/NemoChonk-Flash-422B-A24B-Preview/tekken.json" \
   "$HOME/model-lab-data/models/nemochonk-tp4/tekken.json"
ls -lh "$HOME/model-lab-data/models/nemochonk-tp4/"
EOF
}

run_distribute() {
  echo "=== [2/2] Distributing TP4 packs across 4-Spark 200GbE ring ==="
  # Parallel Wave 1: magnolia -> willow (rank0 + tekken.json) AND magnolia -> cypress (rank2)
  (ssh -o BatchMode=yes willow 'python3 ~/bloodchonk/scripts/ring_cp.py --recv --ip 10.201.0.1 --port 29620 --out-dir ~/model-lab-data/models/nemochonk-tp4 --count 3') &
  P_W=$!
  (ssh -o BatchMode=yes cypress 'python3 ~/bloodchonk/scripts/ring_cp.py --recv --ip 10.202.0.1 --port 29621 --out-dir ~/model-lab-data/models/nemochonk-tp4 --count 2') &
  P_C=$!

  (ssh -o BatchMode=yes magnolia 'python3 ~/bloodchonk/scripts/ring_cp.py --send --ip 10.201.0.1 --port 29620 ~/model-lab-data/models/nemochonk-tp4/rank0.json ~/model-lab-data/models/nemochonk-tp4/tekken.json ~/model-lab-data/models/nemochonk-tp4/rank0.bcw') &
  S_W=$!
  (ssh -o BatchMode=yes magnolia 'python3 ~/bloodchonk/scripts/ring_cp.py --send --ip 10.202.0.1 --port 29621 ~/model-lab-data/models/nemochonk-tp4/rank2.json ~/model-lab-data/models/nemochonk-tp4/rank2.bcw') &
  S_C=$!

  wait_for_transfers "$S_W" "$S_C" "$P_W" "$P_C"
  echo "Wave 1 complete (willow=rank0, cypress=rank2)!"

  # Wave 2: magnolia -> maple (rank3) relayed in-memory through cypress 200GbE (10.202.0.1 -> 10.203.0.2)!
  (ssh -o BatchMode=yes maple 'python3 ~/bloodchonk/scripts/ring_cp.py --recv --ip 10.203.0.2 --port 29622 --out-dir ~/model-lab-data/models/nemochonk-tp4 --count 2') &
  P_M=$!
  (ssh -o BatchMode=yes cypress 'python3 - <<PY
import socket, threading
def pump(a, b):
    try:
        while True:
            d = a.recv(4*1024*1024)
            if not d: break
            b.sendall(d)
    finally:
        try: b.shutdown(socket.SHUT_WR)
        except OSError: pass
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("10.202.0.1", 29623)); srv.listen(4)
for _ in range(2):
    inc, _ = srv.accept()
    out = socket.create_connection(("10.203.0.2", 29622), timeout=30)
    out.settimeout(None)
    t1 = threading.Thread(target=pump, args=(inc, out))
    t2 = threading.Thread(target=pump, args=(out, inc))
    t1.start(); t2.start(); t1.join(); t2.join()
    inc.close(); out.close()
srv.close()
PY') &
  P_R=$!
  sleep 1
  ssh -o BatchMode=yes magnolia 'python3 ~/bloodchonk/scripts/ring_cp.py --send --ip 10.202.0.1 --port 29623 ~/model-lab-data/models/nemochonk-tp4/rank3.json ~/model-lab-data/models/nemochonk-tp4/rank3.bcw' &
  S_M=$!
  wait_for_transfers "$S_M" "$P_R" "$P_M"
  echo "Wave 2 complete (maple=rank3)! All 4 Sparks have their TP4 packs!"
}

case "$cmd" in
  shard) run_shard ;;
  distribute) run_distribute ;;
  all) run_shard && run_distribute ;;
  *) echo "Usage: $0 {shard|distribute|all}"; exit 2 ;;
esac
