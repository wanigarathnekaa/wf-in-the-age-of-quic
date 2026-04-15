#!/usr/bin/env bash
# deploy_v9_bounded.sh — push the patched connection.go to the server,
# rebuild the proxy binary, rebuild the docker client image, and (optionally)
# launch a fresh v9-bounded120 collection campaign.
#
# Run this from the LOCAL Mac, not on the server. SSH alias `research-lab` must work.
#
# Usage:
#   bash deploy_v9_bounded.sh                       # push + rebuild only
#   bash deploy_v9_bounded.sh --collect             # also start collection
#
# The new collection is labelled `v9-bounded120` so it never overwrites the
# existing v8-improved120 (unbounded) results. Both sets are retained for the
# planned "bounded vs unbounded" comparison experiment.

set -euo pipefail

REMOTE="research-lab"
REMOTE_REPO="~/wf-in-the-age-of-quic"
REMOTE_FETCH="${REMOTE_REPO}/workflows/fetch-any-quic"
LOCAL_CONNECTION="$(cd "$(dirname "$0")" && pwd)/docker/client/quic-go-custom/connection.go"

START_COLLECT=false
for arg in "$@"; do
    case "$arg" in
        --collect) START_COLLECT=true ;;
        *) echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done

echo "[1/4] Verifying SSH reachability"
ssh -o BatchMode=yes -o ConnectTimeout=10 "${REMOTE}" 'echo ok' \
    || { echo "SSH to ${REMOTE} failed; tunnel/server down" >&2; exit 1; }

echo "[2/4] Pushing patched connection.go"
scp "${LOCAL_CONNECTION}" "${REMOTE}:${REMOTE_FETCH}/docker/client/quic-go-custom/connection.go"

echo "[3/4] Rebuilding proxy binary inside the docker client image"
ssh "${REMOTE}" bash -s <<'REMOTE_BUILD'
set -euo pipefail
cd ~/wf-in-the-age-of-quic/workflows/fetch-any-quic/docker/client
# Build the proxy binary natively first to surface any compile errors
(cd quic-go-custom && go build ./...) || { echo "go build failed" >&2; exit 3; }
# Rebuild the docker client image (which embeds the proxy binary)
docker build --no-cache -t wf-quic-client:v9-bounded . | tail -20
REMOTE_BUILD

if ! $START_COLLECT; then
    echo "[4/4] Skipping collection (--collect not given)."
    exit 0
fi

echo "[4/4] Launching v9-bounded120 collection campaign"
ssh "${REMOTE}" bash -s <<'REMOTE_COLLECT'
set -euo pipefail
cd ~/wf-in-the-age-of-quic/workflows/fetch-any-quic
mkdir -p logs
# Reuse the existing collect script but rename outputs to v9-bounded120
LOG="logs/collect-v9-bounded120-$(date +%Y%m%d-%H%M%S).log"
echo "Logging to ${LOG}"
nohup bash collect-v9-bounded120.sh > "${LOG}" 2>&1 &
echo "PID: $!"
REMOTE_COLLECT

echo "Done."
echo "Tail the log with:  ssh ${REMOTE} 'tail -f ~/wf-in-the-age-of-quic/workflows/fetch-any-quic/logs/collect-v9-bounded120-*.log'"
