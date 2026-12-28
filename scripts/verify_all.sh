#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=src

echo "=== 1. Unit Tests ==="
python3 -m unittest discover -s tests/unit -v

echo "=== 2. Security Tests ==="
python3 -m unittest discover -s tests/security -v

echo "=== 3. Integration Tests ==="
python3 -m unittest discover -s tests/integration -v

echo "=== 4. Antigravity Plugin Validation ==="
python3 scripts/validate_antigravity_plugin.py .agents/plugins/atlas-agent-team

echo "=== ALL CHECKS PASSED ==="
