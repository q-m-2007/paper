#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION="${1:?usage: run_version.sh main|queryfree}"

bash "$SCRIPT_DIR/run_shared_raw.sh"
bash "$SCRIPT_DIR/run_p1_main.sh"
if [[ "$VERSION" == "queryfree" ]]; then
  bash "$SCRIPT_DIR/run_p1_queryfree.sh"
fi
bash "$SCRIPT_DIR/run_p2_features.sh" "$VERSION"
bash "$SCRIPT_DIR/run_export.sh" "$VERSION"

echo "OFFICIAL_VALID_P1P2_${VERSION}_OK"

