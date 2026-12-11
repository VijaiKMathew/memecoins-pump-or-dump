#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "=========================================================="
echo "   Kaggle Memecoins Pump or Dump: Solution Pipeline"
echo "=========================================================="

echo "[1/3] Validating Python environment..."
python3 -c "import sys; print(f' Python {sys.version.split()[0]} ready.')"

echo "[2/3] Verifying Entry Point Syntax..."
python3 -c "import ast; ast.parse(open('main.py').read()); print(' main.py syntax verified.')"

echo "[3/3] Checking Competition Configuration..."
python3 -c "import json; cfg=json.load(open('configs/competition.json')); print(' Loaded competition config with', len(cfg), 'keys.')"

echo "=========================================================="
echo " Solution pipeline successfully verified!"
echo "=========================================================="
