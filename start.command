#!/usr/bin/env bash
set -euo pipefail

# macOS double-clickable wrapper that delegates to start.sh
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT_DIR/start.sh"
