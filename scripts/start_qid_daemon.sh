#!/usr/bin/env bash
# Start persistent hardware NVMe queue broker (qid_daemon) so multiple benchmark runs
# reuse claimed /dev/mflashkv_target QIDs without triggering kernel MFLASHKV_LOCAL_RETIRED.
#
# Usage:
#   ./scripts/start_qid_daemon.sh                      # Auto-picks 4 NVME_READY queues across SSDs
#   ./scripts/start_qid_daemon.sh 0:9 1:9 0:10 1:10    # Explicit SSD_INDEX:QID list

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SOCK="${MFLASHKV_QID_SOCK:-/tmp/mflashkv_qid.sock}"
NUM_LINKS="${MFLASHKV_LINKS:-4}"

if [[ -S "$SOCK" ]] && pgrep -f "qid_daemon $SOCK" >/dev/null 2>&1; then
    echo "[start_qid_daemon] qid_daemon already running on $SOCK"
    exit 0
fi

if [[ ! -x build/bin/qid_daemon || ! -x build/bin/query_queues ]]; then
    make tools
fi

if [[ $# -gt 0 ]]; then
    QIDS=("$@")
else
    read -r -a QIDS <<< "$(./build/bin/query_queues --auto-pick "$NUM_LINKS")"
fi

echo "[start_qid_daemon] Claiming QIDs (${QIDS[*]}) on $SOCK ..."
nohup ./build/bin/qid_daemon "$SOCK" "${QIDS[@]}" > /tmp/mflashkv_qid_daemon.log 2>&1 &
DAEMON_PID=$!

for _ in $(seq 1 30); do
    if [[ -S "$SOCK" ]]; then
        echo "[start_qid_daemon] READY (pid=$DAEMON_PID, log=/tmp/mflashkv_qid_daemon.log)"
        exit 0
    fi
    sleep 0.1
done

echo "ERROR: qid_daemon failed to start; see /tmp/mflashkv_qid_daemon.log" >&2
cat /tmp/mflashkv_qid_daemon.log >&2 || true
exit 1
